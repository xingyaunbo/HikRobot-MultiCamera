#include "detectpage.h"

#include <algorithm>

#include <QtConcurrent/QtConcurrentRun>

#include <QCheckBox>
#include <QComboBox>
#include <QDebug>
#include <QDoubleSpinBox>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImage>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QPixmap>
#include <QPushButton>
#include <QResizeEvent>
#include <QRubberBand>
#include <QScrollArea>
#include <QSpinBox>
#include <QSplitter>
#include <QUrl>
#include <QVBoxLayout>

namespace {
constexpr int kDebounceMs = 90;

// 按“结果视图”下拉框生成显示图（后台线程和界面线程共用同一套渲染逻辑）
cv::Mat renderForView(const cv::Mat& image, const defect::Result& r, int viewIndex)
{
    switch (viewIndex) {
        case 1:
            return defect::renderResidual(r);
        case 2:
            return defect::renderMask(r);
        case 3: {
            if (!r.roiActive || r.roiMask.empty()) {
                cv::Mat gray, out;
                cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
                cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
                return out;
            }
            cv::Mat out;
            cv::cvtColor(r.roiMask, out, cv::COLOR_GRAY2BGR);
            return out;
        }
        case 4:
            return defect::renderHighlight(r);
        default:
            return defect::renderOverlay(image, r);
    }
}
}  // namespace

// ============================================================
// ImageView
// ============================================================
ImageView::ImageView(const QString& title, QWidget* parent)
    : QLabel(parent), m_title(title)
{
    setAlignment(Qt::AlignCenter);
    setMinimumSize(360, 260);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    setMouseTracking(false);   // 不跟踪悬停，鼠标移动不触发任何重绘逻辑
    setStyleSheet(QStringLiteral(
        "QLabel { background:#1c1c1c; border:1px solid #3a3a3a; color:#8a8a8a; }"));
    setText(title);
}

QSize ImageView::sizeHint() const
{
    // 固定建议尺寸：QLabel 默认会按 pixmap 计算 sizeHint，
    // 在 QSplitter/QScrollArea 里会被反复 resize -> 反复缩放图片，表现为“鼠标一进来就卡”。
    return QSize(480, 360);
}

void ImageView::setImage(const cv::Mat& mat)
{
    if (mat.empty()) {
        clearImage();
        return;
    }

    // 大图先缩到接近显示尺寸再转 QImage：避免整幅大图在 UI 线程做转换，滑条才跟手
    cv::Mat src = mat;
    const int maxDim = std::max({width(), height(), 1280});
    if (src.cols > maxDim || src.rows > maxDim) {
        const double s = static_cast<double>(maxDim) / std::max(src.cols, src.rows);
        cv::Mat small;
        cv::resize(src, small, cv::Size(), s, s, cv::INTER_AREA);
        src = small;
    }

    cv::Mat rgb;
    if (src.channels() == 1) {
        cv::cvtColor(src, rgb, cv::COLOR_GRAY2RGB);
    } else if (src.channels() == 4) {
        cv::cvtColor(src, rgb, cv::COLOR_BGRA2RGB);
    } else {
        cv::cvtColor(src, rgb, cv::COLOR_BGR2RGB);
    }

    m_image = QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                     QImage::Format_RGB888)
                  .copy();
    m_lastRenderSize = QSize();   // 新图必须重绘一次
    updatePixmap();
}

void ImageView::clearImage()
{
    m_image = QImage();
    m_pixmap = QPixmap();
    m_displayRect = QRect();
    m_lastRenderSize = QSize();
    setPixmap(QPixmap());
    setText(m_title);
}

void ImageView::setRoiSelectionEnabled(bool enabled)
{
    m_roiEnabled = enabled;
    setCursor(enabled ? Qt::CrossCursor : Qt::ArrowCursor);
    if (!enabled && m_band) {
        m_band->hide();
    }
}

void ImageView::resizeEvent(QResizeEvent* event)
{
    QLabel::resizeEvent(event);
    updatePixmap();
}

void ImageView::updatePixmap()
{
    if (m_image.isNull()) {
        m_pixmap = QPixmap();
        m_displayRect = QRect();
        setText(m_title);
        return;
    }
    setText(QString());

    // 尺寸没变就直接复用上一张 pixmap：避免 resize 事件反复做平滑缩放（这是卡顿的主因之一）
    const QSize target = size();
    if (target == m_lastRenderSize && !m_pixmap.isNull()) {
        return;
    }
    if (target.width() <= 20 || target.height() <= 20) {
        return;
    }
    m_lastRenderSize = target;

    QElapsedTimer timer;
    timer.start();

    m_pixmap = QPixmap::fromImage(m_image);
    // 预缩放阶段已用 INTER_AREA 保证质量，这里用快速缩放即可，避免 Smooth 在大图上的高开销
    m_pixmap = m_pixmap.scaled(target, Qt::KeepAspectRatio, Qt::FastTransformation);
    setPixmap(m_pixmap);

    m_displayRect = QRect((width() - m_pixmap.width()) / 2,
                          (height() - m_pixmap.height()) / 2,
                          m_pixmap.width(), m_pixmap.height());

    if (timer.elapsed() > 25) {
        qDebug() << "[detect] ImageView 缩放耗时" << timer.elapsed() << "ms"
                 << target.width() << "x" << target.height();
    }
}

QRect ImageView::toImageRect(const QRect& widgetRect) const
{
    if (m_image.isNull() || m_displayRect.isEmpty()) return QRect();

    const QRect hit = widgetRect.normalized().intersected(m_displayRect);
    if (hit.width() < 3 || hit.height() < 3) return QRect();

    const double sx = static_cast<double>(m_image.width()) / m_displayRect.width();
    const double sy = static_cast<double>(m_image.height()) / m_displayRect.height();

    int x1 = qRound((hit.left() - m_displayRect.left()) * sx);
    int y1 = qRound((hit.top() - m_displayRect.top()) * sy);
    int x2 = qRound((hit.right() + 1 - m_displayRect.left()) * sx);
    int y2 = qRound((hit.bottom() + 1 - m_displayRect.top()) * sy);

    x1 = std::clamp(x1, 0, m_image.width() - 1);
    y1 = std::clamp(y1, 0, m_image.height() - 1);
    x2 = std::clamp(x2, x1 + 1, m_image.width());
    y2 = std::clamp(y2, y1 + 1, m_image.height());

    return QRect(x1, y1, x2 - x1, y2 - y1);
}

void ImageView::mousePressEvent(QMouseEvent* event)
{
    if (!m_roiEnabled || event->button() != Qt::LeftButton || m_image.isNull()) {
        QLabel::mousePressEvent(event);
        return;
    }
    m_dragStart = event->pos();
    if (!m_band) {
        m_band = new QRubberBand(QRubberBand::Rectangle, this);
    }
    m_band->setGeometry(QRect(m_dragStart, QSize()));
    m_band->show();
}

void ImageView::mouseMoveEvent(QMouseEvent* event)
{
    if (m_roiEnabled && m_band && m_band->isVisible()) {
        m_band->setGeometry(QRect(m_dragStart, event->pos()).normalized());
    } else {
        QLabel::mouseMoveEvent(event);
    }
}

void ImageView::mouseReleaseEvent(QMouseEvent* event)
{
    if (!m_roiEnabled || !m_band || !m_band->isVisible()) {
        QLabel::mouseReleaseEvent(event);
        return;
    }
    m_band->hide();

    const QRect rect = toImageRect(m_band->geometry());
    if (!rect.isEmpty()) {
        emit roiSelected(rect);
    }
}

// ============================================================
// DetectPage
// ============================================================
DetectPage::DetectPage(QWidget* parent) : QWidget(parent)
{
    buildUi();
    setAcceptDrops(true);

    m_watcher = new QFutureWatcher<DetectOutcome>(this);
    connect(m_watcher, &QFutureWatcher<DetectOutcome>::finished,
            this, &DetectPage::onDetectFinished);
}

DetectPage::~DetectPage()
{
    if (m_watcher && m_watcher->isRunning())
        m_watcher->waitForFinished();
}

void DetectPage::buildUi()
{
    m_debounce.setSingleShot(true);
    m_debounce.setInterval(kDebounceMs);
    connect(&m_debounce, &QTimer::timeout, this, &DetectPage::process);

    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(6, 6, 6, 6);
    layout->setSpacing(8);

    auto* splitter = new QSplitter(Qt::Horizontal, this);
    m_viewOrig = new ImageView(QStringLiteral("原始图像 / 产品分割"), splitter);
    m_viewResult = new ImageView(QStringLiteral("检测结果"), splitter);
    splitter->addWidget(m_viewOrig);
    splitter->addWidget(m_viewResult);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 1);
    layout->addWidget(splitter, 1);

    // ---------- 右侧参数面板（放到滚动区，参数多也能完整显示）----------
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFixedWidth(348);
    scroll->setFrameShape(QFrame::NoFrame);
    // 固定滚动条策略，避免内容宽度变化时横向滚动条反复出现/消失引起布局抖动
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);

    auto* panel = new QWidget(scroll);
    panel->setMinimumWidth(320);
    auto* panelLayout = new QVBoxLayout(panel);
    panelLayout->setContentsMargins(6, 0, 6, 0);
    scroll->setWidget(panel);
    layout->addWidget(scroll, 0);

    // ===== 图像 =====
    auto* fileBox = new QGroupBox(QStringLiteral("图像"), panel);
    auto* fileLayout = new QVBoxLayout(fileBox);

    auto* buttonRow = new QHBoxLayout();
    auto* btnOpen = new QPushButton(QStringLiteral("打开图片"), fileBox);
    auto* btnSave = new QPushButton(QStringLiteral("保存结果"), fileBox);
    buttonRow->addWidget(btnOpen);
    buttonRow->addWidget(btnSave);
    fileLayout->addLayout(buttonRow);

    m_labelFile = new QLabel(QStringLiteral("未加载图片（可把相机拍的照片 drag 进来）"), fileBox);
    m_labelFile->setWordWrap(true);
    fileLayout->addWidget(m_labelFile);
    panelLayout->addWidget(fileBox);

    // ===== 1. 预处理 =====
    auto* preBox = new QGroupBox(QStringLiteral("预处理"), panel);
    auto* preForm = new QFormLayout(preBox);
    preForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_chkFlat = new QCheckBox(QStringLiteral("平场校正（去亮度梯度）"), preBox);
    m_chkFlat->setChecked(true);
    m_spinFfDiv = new QDoubleSpinBox(preBox);
    m_spinFfDiv->setRange(2.0, 32.0);
    m_spinFfDiv->setSingleStep(1.0);
    m_spinFfDiv->setValue(8.0);
    m_spinFfDiv->setToolTip(QStringLiteral("高斯背景 σ = 视野最大边 / 该值，越大越只拟合缓变背景"));
    m_spinFfTarget = new QDoubleSpinBox(preBox);
    m_spinFfTarget->setRange(32.0, 224.0);
    m_spinFfTarget->setSingleStep(8.0);
    m_spinFfTarget->setValue(128.0);
    m_spinFfTarget->setToolTip(QStringLiteral("校正后背景目标灰度"));

    m_chkHighlight = new QCheckBox(QStringLiteral("去高光（缺陷标待复检）"), preBox);
    m_chkHighlight->setChecked(true);
    m_spinHlThresh = new QSpinBox(preBox);
    m_spinHlThresh->setRange(150, 255);
    m_spinHlThresh->setValue(245);
    m_spinHlDilate = new QSpinBox(preBox);
    m_spinHlDilate->setRange(1, 31);
    m_spinHlDilate->setSingleStep(2);
    m_spinHlDilate->setValue(5);
    m_spinInpaintR = new QDoubleSpinBox(preBox);
    m_spinInpaintR->setRange(0.5, 15.0);
    m_spinInpaintR->setSingleStep(0.5);
    m_spinInpaintR->setValue(3.0);

    m_cmbDenoise = new QComboBox(preBox);
    m_cmbDenoise->addItem(QStringLiteral("双边滤波"));
    m_cmbDenoise->addItem(QStringLiteral("中值滤波"));
    m_cmbDenoise->addItem(QStringLiteral("不去噪"));
    m_spinDenoiseK = new QSpinBox(preBox);
    m_spinDenoiseK->setRange(1, 31);
    m_spinDenoiseK->setSingleStep(2);
    m_spinDenoiseK->setValue(5);

    m_chkClahe = new QCheckBox(QStringLiteral("局部对比度增强 CLAHE"), preBox);
    m_chkClahe->setChecked(false);   // 实拍纹理强时容易放大噪声，默认关
    m_chkClahe->setToolTip(QStringLiteral("拉开局部对比；噪声/纹理明显的实拍图建议先关闭"));
    m_spinClaheClip = new QDoubleSpinBox(preBox);
    m_spinClaheClip->setRange(0.5, 10.0);
    m_spinClaheClip->setSingleStep(0.5);
    m_spinClaheClip->setValue(2.5);
    m_spinClaheTile = new QSpinBox(preBox);
    m_spinClaheTile->setRange(2, 32);
    m_spinClaheTile->setValue(8);

    preForm->addRow(m_chkFlat);
    preForm->addRow(QStringLiteral("背景 σ 除数"), m_spinFfDiv);
    preForm->addRow(QStringLiteral("目标灰度"), m_spinFfTarget);
    preForm->addRow(m_chkHighlight);
    preForm->addRow(QStringLiteral("高光阈值"), m_spinHlThresh);
    preForm->addRow(QStringLiteral("膨胀核"), m_spinHlDilate);
    preForm->addRow(QStringLiteral("修补半径"), m_spinInpaintR);
    preForm->addRow(QStringLiteral("去噪方式"), m_cmbDenoise);
    preForm->addRow(QStringLiteral("去噪核"), m_spinDenoiseK);
    preForm->addRow(m_chkClahe);
    preForm->addRow(QStringLiteral("CLAHE clip"), m_spinClaheClip);
    preForm->addRow(QStringLiteral("CLAHE 分块"), m_spinClaheTile);
    panelLayout->addWidget(preBox);

    // ===== 2. 产品分割 (ROI) =====
    auto* roiBox = new QGroupBox(QStringLiteral("产品分割 (ROI)"), panel);
    auto* roiForm = new QFormLayout(roiBox);
    roiForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_cmbRoi = new QComboBox(roiBox);
    m_cmbRoi->addItem(QStringLiteral("自动分割 (Otsu)"));
    m_cmbRoi->addItem(QStringLiteral("手动框选"));
    m_cmbRoi->addItem(QStringLiteral("全图"));
    m_cmbRoi->addItem(QStringLiteral("自适应阈值"));

    m_cmbPolarity = new QComboBox(roiBox);
    m_cmbPolarity->addItem(QStringLiteral("自动判断"));
    m_cmbPolarity->addItem(QStringLiteral("亮产品"));
    m_cmbPolarity->addItem(QStringLiteral("暗产品"));

    m_spinSegOffset = new QDoubleSpinBox(roiBox);
    m_spinSegOffset->setRange(-60.0, 60.0);
    m_spinSegOffset->setSingleStep(1.0);
    m_spinSegOffset->setValue(0.0);

    m_spinRoiAdBlock = new QSpinBox(roiBox);
    m_spinRoiAdBlock->setRange(3, 301);
    m_spinRoiAdBlock->setSingleStep(2);
    m_spinRoiAdBlock->setValue(51);

    m_spinRoiAdC = new QDoubleSpinBox(roiBox);
    m_spinRoiAdC->setRange(0.0, 50.0);
    m_spinRoiAdC->setSingleStep(1.0);
    m_spinRoiAdC->setValue(10.0);

    roiForm->addRow(QStringLiteral("分割方式"), m_cmbRoi);
    roiForm->addRow(QStringLiteral("产品极性"), m_cmbPolarity);
    roiForm->addRow(QStringLiteral("Otsu 偏移"), m_spinSegOffset);
    roiForm->addRow(QStringLiteral("自适应窗口"), m_spinRoiAdBlock);
    roiForm->addRow(QStringLiteral("自适应 C"), m_spinRoiAdC);

    m_labelRoiHint = new QLabel(QStringLiteral("按灰度自动分割最大连通域（光照均匀时使用）"), roiBox);
    m_labelRoiHint->setWordWrap(true);
    roiForm->addRow(m_labelRoiHint);
    panelLayout->addWidget(roiBox);

    // ===== 3. 缺陷增强 =====
    auto* enhBox = new QGroupBox(QStringLiteral("缺陷增强"), panel);
    auto* enhForm = new QFormLayout(enhBox);
    enhForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_cmbBg = new QComboBox(enhBox);
    m_cmbBg->addItem(QStringLiteral("黑帽（黑点）"));
    m_cmbBg->addItem(QStringLiteral("高斯差分 DOG"));
    m_cmbBg->addItem(QStringLiteral("局部均值"));
    m_cmbBg->addItem(QStringLiteral("Gabor 多方向（划痕）"));
    m_cmbBg->addItem(QStringLiteral("Sobel 梯度（磕碰/凹坑）"));

    m_spinBgSize = new QSpinBox(enhBox);
    m_spinBgSize->setRange(3, 301);
    m_spinBgSize->setSingleStep(2);
    m_spinBgSize->setValue(15);
    m_spinBgSize->setToolTip(QStringLiteral("黑帽结构元取缺陷直径的 2~3 倍，如 15×15"));

    m_spinGaborLambda = new QDoubleSpinBox(enhBox);
    m_spinGaborLambda->setRange(2.0, 40.0);
    m_spinGaborLambda->setSingleStep(1.0);
    m_spinGaborLambda->setValue(8.0);
    m_spinGaborKernel = new QSpinBox(enhBox);
    m_spinGaborKernel->setRange(3, 51);
    m_spinGaborKernel->setSingleStep(2);
    m_spinGaborKernel->setValue(15);
    m_spinGaborStep = new QSpinBox(enhBox);
    m_spinGaborStep->setRange(5, 45);
    m_spinGaborStep->setSingleStep(5);
    m_spinGaborStep->setValue(15);

    enhForm->addRow(QStringLiteral("增强算子"), m_cmbBg);
    enhForm->addRow(QStringLiteral("结构元/窗口"), m_spinBgSize);
    enhForm->addRow(QStringLiteral("Gabor 波长"), m_spinGaborLambda);
    enhForm->addRow(QStringLiteral("Gabor 核"), m_spinGaborKernel);
    enhForm->addRow(QStringLiteral("方向步进(°)"), m_spinGaborStep);
    panelLayout->addWidget(enhBox);

    // ===== 4. 阈值分割 =====
    auto* segBox = new QGroupBox(QStringLiteral("阈值分割"), panel);
    auto* segForm = new QFormLayout(segBox);
    segForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_cmbSeg = new QComboBox(segBox);
    m_cmbSeg->addItem(QStringLiteral("全局稳健 (中位数+kσ)"));
    m_cmbSeg->addItem(QStringLiteral("局部 μ+kσ"));
    m_cmbSeg->addItem(QStringLiteral("自适应阈值"));

    m_spinK = new QDoubleSpinBox(segBox);
    m_spinK->setRange(1.0, 10.0);
    m_spinK->setSingleStep(0.5);
    m_spinK->setValue(4.0);

    m_spinLocalWin = new QSpinBox(segBox);
    m_spinLocalWin->setRange(3, 301);
    m_spinLocalWin->setSingleStep(2);
    m_spinLocalWin->setValue(31);

    m_spinLocalK = new QDoubleSpinBox(segBox);
    m_spinLocalK->setRange(1.0, 10.0);
    m_spinLocalK->setSingleStep(0.5);
    m_spinLocalK->setValue(3.5);

    m_spinSegAdBlock = new QSpinBox(segBox);
    m_spinSegAdBlock->setRange(3, 301);
    m_spinSegAdBlock->setSingleStep(2);
    m_spinSegAdBlock->setValue(51);

    m_spinSegAdC = new QDoubleSpinBox(segBox);
    m_spinSegAdC->setRange(0.0, 50.0);
    m_spinSegAdC->setSingleStep(1.0);
    m_spinSegAdC->setValue(8.0);

    m_spinContrast = new QDoubleSpinBox(segBox);
    m_spinContrast->setRange(0.0, 120.0);
    m_spinContrast->setSingleStep(1.0);
    m_spinContrast->setValue(15.0);

    segForm->addRow(QStringLiteral("分割方式"), m_cmbSeg);
    segForm->addRow(QStringLiteral("灵敏度 k"), m_spinK);
    segForm->addRow(QStringLiteral("局部窗口"), m_spinLocalWin);
    segForm->addRow(QStringLiteral("局部 k"), m_spinLocalK);
    segForm->addRow(QStringLiteral("自适应窗口"), m_spinSegAdBlock);
    segForm->addRow(QStringLiteral("自适应 C"), m_spinSegAdC);
    segForm->addRow(QStringLiteral("最小响应"), m_spinContrast);
    panelLayout->addWidget(segBox);

    // ===== 5. 后处理与判定 =====
    auto* postBox = new QGroupBox(QStringLiteral("后处理与判定"), panel);
    auto* postForm = new QFormLayout(postBox);
    postForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_spinMinArea = new QSpinBox(postBox);
    m_spinMinArea->setRange(1, 100000);
    m_spinMinArea->setValue(10);

    m_spinMaxArea = new QSpinBox(postBox);
    m_spinMaxArea->setRange(1, 1000000);
    m_spinMaxArea->setValue(20000);

    m_spinMinAspect = new QDoubleSpinBox(postBox);
    m_spinMinAspect->setRange(1.0, 100.0);
    m_spinMinAspect->setSingleStep(0.5);
    m_spinMinAspect->setValue(1.0);

    m_spinMaxAspect = new QDoubleSpinBox(postBox);
    m_spinMaxAspect->setRange(1.0, 1000.0);
    m_spinMaxAspect->setSingleStep(5.0);
    m_spinMaxAspect->setValue(1000.0);

    m_spinMinCirc = new QDoubleSpinBox(postBox);
    m_spinMinCirc->setRange(0.0, 1.0);
    m_spinMinCirc->setSingleStep(0.05);
    m_spinMinCirc->setValue(0.0);

    m_spinScratchAspect = new QDoubleSpinBox(postBox);
    m_spinScratchAspect->setRange(1.5, 30.0);
    m_spinScratchAspect->setSingleStep(0.5);
    m_spinScratchAspect->setValue(3.0);

    m_spinSpotCirc = new QDoubleSpinBox(postBox);
    m_spinSpotCirc->setRange(0.1, 1.0);
    m_spinSpotCirc->setSingleStep(0.05);
    m_spinSpotCirc->setValue(0.6);

    postForm->addRow(QStringLiteral("最小面积"), m_spinMinArea);
    postForm->addRow(QStringLiteral("最大面积"), m_spinMaxArea);
    postForm->addRow(QStringLiteral("长宽比下限"), m_spinMinAspect);
    postForm->addRow(QStringLiteral("长宽比上限"), m_spinMaxAspect);
    postForm->addRow(QStringLiteral("圆度下限"), m_spinMinCirc);
    postForm->addRow(QStringLiteral("划痕长宽比"), m_spinScratchAspect);
    postForm->addRow(QStringLiteral("黑点圆度"), m_spinSpotCirc);
    panelLayout->addWidget(postBox);

    // ===== 结果视图与统计 =====
    auto* viewBox = new QGroupBox(QStringLiteral("结果"), panel);
    auto* viewForm = new QFormLayout(viewBox);
    viewForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    m_cmbView = new QComboBox(viewBox);
    m_cmbView->addItem(QStringLiteral("标注图"));
    m_cmbView->addItem(QStringLiteral("残差热力图"));
    m_cmbView->addItem(QStringLiteral("缺陷掩膜"));
    m_cmbView->addItem(QStringLiteral("产品分割掩膜"));
    m_cmbView->addItem(QStringLiteral("高光掩膜"));
    viewForm->addRow(QStringLiteral("显示"), m_cmbView);

    m_labelStats = new QLabel(QStringLiteral("检出数量：-"), viewBox);
    m_labelStats->setWordWrap(true);
    viewForm->addRow(m_labelStats);
    panelLayout->addWidget(viewBox);

    m_labelStatus = new QLabel(QStringLiteral("就绪：打开一张图片开始检测"), panel);
    m_labelStatus->setWordWrap(true);
    panelLayout->addWidget(m_labelStatus);

    auto* btnReset = new QPushButton(QStringLiteral("恢复默认参数"), panel);
    panelLayout->addWidget(btnReset);
    panelLayout->addStretch(1);

    // ===== 信号 =====
    connect(btnOpen, &QPushButton::clicked, this, &DetectPage::onOpen);
    connect(btnSave, &QPushButton::clicked, this, &DetectPage::onSave);
    connect(btnReset, &QPushButton::clicked, this, &DetectPage::onReset);

    auto refresh = [this]() {
        updateEnabledState();
        if (!m_image.empty()) m_debounce.start();
    };

    // 预处理
    connect(m_chkFlat, &QCheckBox::toggled, this, [refresh](bool) { refresh(); });
    connect(m_chkHighlight, &QCheckBox::toggled, this, [refresh](bool) { refresh(); });
    connect(m_chkClahe, &QCheckBox::toggled, this, [refresh](bool) { refresh(); });
    connect(m_spinFfDiv, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinFfTarget, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinHlThresh, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinHlDilate, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinInpaintR, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_cmbDenoise, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinDenoiseK, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinClaheClip, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinClaheTile, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });

    // ROI
    connect(m_cmbRoi, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this, refresh](int) { refresh(); });
    connect(m_cmbPolarity, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinSegOffset, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinRoiAdBlock, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinRoiAdC, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_viewOrig, &ImageView::roiSelected, this, &DetectPage::onRoiSelected);

    // 增强
    connect(m_cmbBg, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinBgSize, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinGaborLambda, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinGaborKernel, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinGaborStep, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });

    // 分割
    connect(m_cmbSeg, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinK, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinLocalWin, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinLocalK, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinSegAdBlock, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinSegAdC, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinContrast, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });

    // 后处理
    connect(m_spinMinArea, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinMaxArea, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [refresh](int) { refresh(); });
    connect(m_spinMinAspect, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinMaxAspect, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinMinCirc, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinScratchAspect, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });
    connect(m_spinSpotCirc, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [refresh](double) { refresh(); });

    connect(m_cmbView, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int) { updateResultView(); });

    updateEnabledState();
}

/**
 * 根据勾选/下拉项启用或置灰相关参数：
 * 只把“当前无效”的控件灰掉，避免调参时误以为改了没生效。
 */
void DetectPage::updateEnabledState()
{
    // 预处理
    m_spinFfDiv->setEnabled(m_chkFlat->isChecked());
    m_spinFfTarget->setEnabled(m_chkFlat->isChecked());
    m_spinHlThresh->setEnabled(m_chkHighlight->isChecked());
    m_spinHlDilate->setEnabled(m_chkHighlight->isChecked());
    m_spinInpaintR->setEnabled(m_chkHighlight->isChecked());
    m_spinDenoiseK->setEnabled(m_cmbDenoise->currentIndex() != 2);
    m_spinClaheClip->setEnabled(m_chkClahe->isChecked());
    m_spinClaheTile->setEnabled(m_chkClahe->isChecked());

    // ROI
    const int roi = m_cmbRoi->currentIndex();
    m_spinSegOffset->setEnabled(roi == 0);
    m_spinRoiAdBlock->setEnabled(roi == 3);
    m_spinRoiAdC->setEnabled(roi == 3);
    m_cmbPolarity->setEnabled(roi != 1);
    m_viewOrig->setRoiSelectionEnabled(roi == 1);

    if (roi == 0) {
        m_labelRoiHint->setText(QStringLiteral("Otsu + 最大连通域（光照均匀时使用）"));
    } else if (roi == 1) {
        m_labelRoiHint->setText(QStringLiteral("在原图上按住左键拖框选择产品"));
    } else if (roi == 2) {
        m_labelRoiHint->setText(QStringLiteral("整幅图都参与检测"));
    } else {
        m_labelRoiHint->setText(QStringLiteral("局部自适应阈值，适合光照不均/反光"));
    }

    // 增强
    const int bg = m_cmbBg->currentIndex();
    m_spinBgSize->setEnabled(bg != 3);          // Gabor 不用结构元尺寸
    m_spinGaborLambda->setEnabled(bg == 3);
    m_spinGaborKernel->setEnabled(bg == 3);
    m_spinGaborStep->setEnabled(bg == 3);

    // 分割
    const int seg = m_cmbSeg->currentIndex();
    m_spinK->setEnabled(seg == 0);
    m_spinLocalWin->setEnabled(seg == 1);
    m_spinLocalK->setEnabled(seg == 1);
    m_spinSegAdBlock->setEnabled(seg == 2);
    m_spinSegAdC->setEnabled(seg == 2);
}

defect::Params DetectPage::params() const
{
    defect::Params p;

    // 预处理
    p.flatField = m_chkFlat->isChecked();
    p.ffSigmaDiv = m_spinFfDiv->value();
    p.ffTarget = m_spinFfTarget->value();
    p.removeHighlight = m_chkHighlight->isChecked();
    p.highlightThresh = m_spinHlThresh->value();
    p.highlightDilate = m_spinHlDilate->value();
    p.inpaintRadius = m_spinInpaintR->value();
    p.denoise = static_cast<defect::DenoiseMode>(m_cmbDenoise->currentIndex());
    p.denoiseKernel = m_spinDenoiseK->value();
    p.clahe = m_chkClahe->isChecked();
    p.claheClip = m_spinClaheClip->value();
    p.claheTile = m_spinClaheTile->value();

    // ROI
    p.roi = static_cast<defect::RoiMode>(m_cmbRoi->currentIndex());
    switch (m_cmbPolarity->currentIndex()) {
        case 1: p.polarity = defect::Polarity::Bright; break;
        case 2: p.polarity = defect::Polarity::Dark; break;
        default: p.polarity = defect::Polarity::Auto; break;
    }
    p.segOffset = m_spinSegOffset->value();
    p.manualRoi = m_manualRoi;
    p.roiAdaptiveBlock = m_spinRoiAdBlock->value();
    p.roiAdaptiveC = m_spinRoiAdC->value();

    // 增强
    p.bg = static_cast<defect::BgMode>(m_cmbBg->currentIndex());
    p.bgSize = m_spinBgSize->value();
    p.gaborLambda = m_spinGaborLambda->value();
    p.gaborKernel = m_spinGaborKernel->value();
    p.gaborAngleStep = m_spinGaborStep->value();

    // 分割
    p.seg = static_cast<defect::SegMode>(m_cmbSeg->currentIndex());
    p.kSigma = m_spinK->value();
    p.localWin = m_spinLocalWin->value();
    p.localK = m_spinLocalK->value();
    p.segAdaptiveBlock = m_spinSegAdBlock->value();
    p.segAdaptiveC = m_spinSegAdC->value();
    p.minContrast = m_spinContrast->value();

    // 后处理
    p.minArea = m_spinMinArea->value();
    p.maxArea = m_spinMaxArea->value();
    p.minAspect = m_spinMinAspect->value();
    p.maxAspect = m_spinMaxAspect->value();
    p.minCircularity = m_spinMinCirc->value();
    p.scratchAspect = m_spinScratchAspect->value();
    p.spotCircularity = m_spinSpotCirc->value();

    return p;
}

void DetectPage::openImage(const QString& path)
{
    QImage img(path);
    if (img.isNull()) {
        QMessageBox::warning(this, QStringLiteral("打开失败"),
                             QStringLiteral("无法读取图片：\n%1").arg(path));
        return;
    }

    const QImage rgb = img.convertToFormat(QImage::Format_RGB888);
    const cv::Mat view(rgb.height(), rgb.width(), CV_8UC3,
                       const_cast<uchar*>(rgb.constBits()),
                       static_cast<size_t>(rgb.bytesPerLine()));
    cv::cvtColor(view, m_image, cv::COLOR_RGB2BGR);

    m_path = path;
    m_manualRoi = cv::Rect();
    m_labelFile->setText(QStringLiteral("%1\n%2 × %3 像素")
                             .arg(QFileInfo(path).fileName())
                             .arg(m_image.cols)
                             .arg(m_image.rows));

    m_viewOrig->setImage(m_image);
    m_viewResult->clearImage();
    m_labelStatus->setText(QStringLiteral("已加载：%1").arg(QFileInfo(path).fileName()));
    process();
}

void DetectPage::setImage(const cv::Mat& bgr, const QString& name)
{
    if (bgr.empty()) return;

    m_image = bgr.clone();
    m_path.clear();
    m_manualRoi = cv::Rect();
    m_labelFile->setText(QStringLiteral("%1\n%2 × %3 像素")
                             .arg(name.isEmpty() ? QStringLiteral("相机图像") : name)
                             .arg(m_image.cols)
                             .arg(m_image.rows));

    m_viewOrig->setImage(m_image);
    m_viewResult->clearImage();
    process();
}

void DetectPage::onOpen()
{
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("打开图片"), QString(),
        QStringLiteral("图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;所有文件 (*.*)"));
    if (!path.isEmpty()) openImage(path);
}

void DetectPage::onRoiSelected(const QRect& roi)
{
    if (m_image.empty() || roi.isEmpty()) return;

    m_manualRoi = cv::Rect(roi.x(), roi.y(), roi.width(), roi.height()) &
                  cv::Rect(0, 0, m_image.cols, m_image.rows);
    m_debounce.start();
}

void DetectPage::onSave()
{
    if (m_image.empty() || m_result.residual.empty()) {
        m_labelStatus->setText(QStringLiteral("没有可保存的结果"));
        return;
    }

    const cv::Mat shown = m_display.empty()
                              ? renderForView(m_image, m_result, m_cmbView->currentIndex())
                              : m_display;
    if (shown.empty()) return;

    const QString base = m_path.isEmpty()
                             ? QStringLiteral("camera")
                             : QFileInfo(m_path).completeBaseName();
    QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("保存结果"),
        base + QStringLiteral("_result.png"),
        QStringLiteral("PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)"));
    if (path.isEmpty()) return;
    if (QFileInfo(path).suffix().isEmpty()) path += QStringLiteral(".png");

    cv::Mat rgb;
    cv::cvtColor(shown, rgb, cv::COLOR_BGR2RGB);
    const QImage out(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                     QImage::Format_RGB888);

    if (out.save(path)) {
        m_labelStatus->setText(QStringLiteral("已保存：%1").arg(path));
    } else {
        QMessageBox::warning(this, QStringLiteral("保存失败"),
                             QStringLiteral("无法写入：\n%1").arg(path));
    }
}

void DetectPage::onReset()
{
    // 全部恢复成 Params 的默认值（不写死任何判定阈值，仍可继续调）
    m_chkFlat->setChecked(true);
    m_spinFfDiv->setValue(8.0);
    m_spinFfTarget->setValue(128.0);
    m_chkHighlight->setChecked(true);
    m_spinHlThresh->setValue(245);
    m_spinHlDilate->setValue(5);
    m_spinInpaintR->setValue(3.0);
    m_cmbDenoise->setCurrentIndex(0);
    m_spinDenoiseK->setValue(5);
    m_chkClahe->setChecked(false);
    m_spinClaheClip->setValue(2.5);
    m_spinClaheTile->setValue(8);

    m_cmbRoi->setCurrentIndex(0);
    m_cmbPolarity->setCurrentIndex(0);
    m_spinSegOffset->setValue(0.0);
    m_spinRoiAdBlock->setValue(51);
    m_spinRoiAdC->setValue(10.0);
    m_manualRoi = cv::Rect();

    m_cmbBg->setCurrentIndex(0);
    m_spinBgSize->setValue(15);
    m_spinGaborLambda->setValue(8.0);
    m_spinGaborKernel->setValue(15);
    m_spinGaborStep->setValue(15);

    m_cmbSeg->setCurrentIndex(0);
    m_spinK->setValue(4.0);
    m_spinLocalWin->setValue(31);
    m_spinLocalK->setValue(3.5);
    m_spinSegAdBlock->setValue(51);
    m_spinSegAdC->setValue(8.0);
    m_spinContrast->setValue(15.0);

    m_spinMinArea->setValue(10);
    m_spinMaxArea->setValue(20000);
    m_spinMinAspect->setValue(1.0);
    m_spinMaxAspect->setValue(1000.0);
    m_spinMinCirc->setValue(0.0);
    m_spinScratchAspect->setValue(3.0);
    m_spinSpotCirc->setValue(0.6);

    m_cmbView->setCurrentIndex(0);
    updateEnabledState();
    process();
}

void DetectPage::process()
{
    if (m_image.empty()) return;

    ++m_requestId;                       // 参数或图片变了，旧结果作废
    if (m_watcher->isRunning()) return;  // 正在算：结束后自动用最新参数补算一次
    startJob();
}

/** 把当前图片和参数交给后台线程池（界面线程立即返回，不会卡住）。 */
void DetectPage::startJob()
{
    if (m_image.empty()) return;

    m_runningId = m_requestId;
    const cv::Mat image = m_image;        // cv::Mat 引用计数，后台线程内安全
    const defect::Params p = params();
    const int view = m_cmbView->currentIndex();

    m_labelStatus->setText(QStringLiteral("检测中..."));
    m_watcher->setFuture(QtConcurrent::run([image, p, view] {
        DetectOutcome o;
        // 算法内部任何 OpenCV 断言/异常都必须在这里接住：
        // 一旦异常穿出 QFuture，界面线程调用 result() 时就会抛 QUnhandledException 直接崩溃。
        try {
            o.result = defect::detect(image, p);
            o.roiView = defect::renderRoi(image, o.result);
            o.dispView = renderForView(image, o.result, view);
        } catch (const cv::Exception& e) {
            o.error = QString::fromUtf8(e.what());
        } catch (const std::exception& e) {
            o.error = QString::fromUtf8(e.what());
        } catch (...) {
            o.error = QStringLiteral("未知异常");
        }
        return o;
    }));
}

void DetectPage::onDetectFinished()
{
    const bool upToDate = (m_runningId == m_requestId);
    if (upToDate) applyOutcome(m_watcher->result());
    if (!upToDate) startJob();
}

/** 把后台算好的结果显示到界面（只做少量赋值和小图缩放，不会阻塞）。 */
void DetectPage::applyOutcome(const DetectOutcome& outcome)
{
    if (!outcome.error.isEmpty()) {
        // 算法异常不再让程序崩溃，只在状态栏提示，保留上一次的结果
        m_labelStatus->setText(QStringLiteral("检测失败: %1").arg(outcome.error));
        qDebug() << "[detect] 算法异常:" << outcome.error;
        return;
    }

    m_result = outcome.result;
    m_display = outcome.dispView;

    m_viewOrig->setImage(outcome.roiView);
    m_viewResult->setImage(outcome.dispView);

    int spots = 0, scratches = 0, dents = 0, recheck = 0;
    for (const auto& d : m_result.defects) {
        switch (d.kind) {
            case defect::DefectKind::Scratch: ++scratches; break;
            case defect::DefectKind::Dent:    ++dents; break;
            default:                          ++spots; break;
        }
        if (d.nearHighlight) ++recheck;
    }

    QString roiText = QStringLiteral("全图");
    if (m_result.roiActive) {
        roiText = QStringLiteral("ROI %1×%2").arg(m_result.roiBox.width).arg(m_result.roiBox.height);
    }

    m_labelStats->setText(
        QStringLiteral("检出：%1 个（点 %2 / 划痕 %3 / 凹坑 %4）\n"
                       "待复检（高光内）：%5 个（高光像素 %6）\n"
                       "区域：%7   阈值：%8\n耗时：%9 ms")
            .arg(static_cast<int>(m_result.defects.size()))
            .arg(spots).arg(scratches).arg(dents)
            .arg(recheck).arg(m_result.highlightPixels)
            .arg(roiText)
            .arg(m_result.threshold, 0, 'f', 1)
            .arg(m_result.elapsedMs, 0, 'f', 1));

    m_labelStatus->setText(
        QStringLiteral("检出 %1 个（待复检 %2）  |  %3  |  耗时 %4 ms")
            .arg(static_cast<int>(m_result.defects.size()))
            .arg(recheck)
            .arg(roiText)
            .arg(m_result.elapsedMs, 0, 'f', 1));

    if (params().roi == defect::RoiMode::Manual && !m_result.roiActive) {
        m_labelStatus->setText(QStringLiteral("请先在左侧原图上按住左键拖框，选出要检测的产品"));
    }
}

void DetectPage::updateResultView()
{
    if (m_image.empty() || m_result.residual.empty()) {
        m_viewResult->clearImage();
        return;
    }
    // 只切换显示方式，不需要重跑检测算法（结果已缓存）
    m_display = renderForView(m_image, m_result, m_cmbView->currentIndex());
    m_viewResult->setImage(m_display);
}

void DetectPage::dragEnterEvent(QDragEnterEvent* event)
{
    if (event->mimeData()->hasUrls()) {
        event->acceptProposedAction();
    }
}

void DetectPage::dropEvent(QDropEvent* event)
{
    const QList<QUrl> urls = event->mimeData()->urls();
    if (urls.isEmpty()) return;

    const QString file = urls.first().toLocalFile();
    if (!file.isEmpty()) {
        openImage(file);
        event->acceptProposedAction();
    }
}
