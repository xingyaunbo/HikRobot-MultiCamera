#include "mainwindow.h"

#include <QAbstractItemView>
#include <QDateTime>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QGridLayout>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QSet>
#include <QSignalBlocker>
#include <QStatusBar>
#include <QTableWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cstring>

// ============================================================
// 通用小工具
// ============================================================
/**
 * 按 itemData（而不是显示文本）选中下拉框项。
 * 相机枚举值通常以数字形式存在 data 里，用 data 匹配可避免中英文/别名不一致的问题。
 */
static void selectComboByData(QComboBox* cb, int data)
{
    const int idx = cb->findData(data);
    if (idx >= 0) cb->setCurrentIndex(idx);
}

/**
 * 把海康像素格式枚举值转成可读名称。
 * 未覆盖的格式直接显示十六进制值，方便排查相机上报了什么类型。
 */
static QString pixName(unsigned v)
{
    switch (v) {
    case PixelType_Gvsp_Mono8:              return "Mono8";
    case PixelType_Gvsp_BayerRG8:           return "BayerRG8";
    case PixelType_Gvsp_BayerGB8:           return "BayerGB8";
    case PixelType_Gvsp_BayerBG8:           return "BayerBG8";
    case PixelType_Gvsp_BayerGR8:           return "BayerGR8";
    case PixelType_Gvsp_BayerRG10:          return "BayerRG10";
    case PixelType_Gvsp_BayerGB10:          return "BayerGB10";
    case PixelType_Gvsp_BayerRG10_Packed:   return "BayerRG10Packed";
    case PixelType_Gvsp_BayerGB10_Packed:   return "BayerGB10Packed";
    case PixelType_Gvsp_BayerRG12:          return "BayerRG12";
    case PixelType_Gvsp_BayerGB12:          return "BayerGB12";
    case PixelType_Gvsp_BayerRG12_Packed:   return "BayerRG12Packed";
    case PixelType_Gvsp_BayerGB12_Packed:   return "BayerGB12Packed";
    case PixelType_Gvsp_RGB8_Packed:        return "RGB8";
    case PixelType_Gvsp_BGR8_Packed:        return "BGR8";
    default:                                return QString("0x%1").arg(v, 0, 16);
    }
}

// ============================================================
// 采集线程
// ============================================================
/**
 * 构造采集线程。
 * 注意：cam 句柄的生命周期由主线程的 CameraSession 管理，
 * 线程本身只使用、不销毁，所以这里用 void* 裸指针而不是智能指针。
 */
GrabThread::GrabThread(int cameraId, void* cam, QObject* parent)
    : QThread(parent), m_id(cameraId), m_cam(cam)
{
}

/** 请求停止采集：只置标志位，真正的退出由 run() 里的循环判断完成。 */
void GrabThread::stop()
{
    m_running = false;
}

/**
 * UI 线程处理完一帧后回调解锁，允许发送下一帧。
 * 与 run() 里的 m_frameBusy 配对使用，实现“界面跟不上就丢帧”。
 */
void GrabThread::frameHandled()
{
    m_frameBusy = false;
}

/**
 * 采集线程主循环：每台相机一个实例，互不影响。
 * 流程：取一帧图像缓冲 -> 统一转成 BGR8 -> 深拷贝成 cv::Mat ->
 *       归还 SDK 缓冲 -> 发信号给界面线程 -> 每秒统计一次帧率。
 */
void GrabThread::run()
{
    QElapsedTimer fpsTimer;
    fpsTimer.start();
    int fpsCount = 0;

    while (m_running) {
        MV_FRAME_OUT info = {0};
        // 200ms 超时：有图立刻返回，没图也不会把线程空转跑满 CPU，
        // 同时保证 stop() 之后最多阻塞 200ms 就能退出循环。
        if (MV_CC_GetImageBuffer(m_cam, &info, 200) != MV_OK)
            continue;

        const int w = info.stFrameInfo.nWidth;
        const int h = info.stFrameInfo.nHeight;
        cv::Mat img;

        if (info.stFrameInfo.enPixelType == PixelType_Gvsp_BGR8_Packed) {
            // 相机已经是 BGR8，直接用 SDK 缓冲构造 Mat 再 clone，
            // clone 是必须的：缓冲归还后内存会被 SDK 复用。
            img = cv::Mat(h, w, CV_8UC3, info.pBufAddr).clone();
        } else {
            // 其它格式（Mono8 / Bayer / RGB8 ...）由 SDK 统一转成 BGR8，
            // 这样上层界面、录像、存图只用处理一种格式。
            MV_CC_PIXEL_CONVERT_PARAM cvt = {0};
            cvt.nWidth = w;
            cvt.nHeight = h;
            cvt.pSrcData = info.pBufAddr;
            cvt.nSrcDataLen = info.stFrameInfo.nFrameLen;
            cvt.enSrcPixelType = info.stFrameInfo.enPixelType;
            cvt.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
            // 输出缓冲按 BGR8 大小（宽*高*3）复用，避免每帧都重新分配
            m_buf.resize(static_cast<size_t>(w) * h * 3);
            cvt.pDstBuffer = m_buf.data();
            cvt.nDstBufferSize = static_cast<unsigned int>(m_buf.size());

            if (MV_CC_ConvertPixelType(m_cam, &cvt) == MV_OK)
                img = cv::Mat(h, w, CV_8UC3, m_buf.data()).clone();   // 同上，必须 clone
        }

        // 无论转换成功与否都要归还缓冲，否则 SDK 缓冲池很快耗尽导致卡采
        MV_CC_FreeImageBuffer(m_cam, &info);
        if (img.empty())
            continue;

        // 界面还没画完上一帧就丢掉这一帧，避免事件队列无限积压；
        // exchange 返回旧值 true 说明上一帧仍在渲染，这一帧直接丢弃。
        if (!m_frameBusy.exchange(true)) {
            emit frameReady(m_id, img);
            ++fpsCount;
        }

        // 每满 1 秒上报一次实际帧率（只统计真正送显的帧，不含丢弃帧）
        const double sec = fpsTimer.elapsed() / 1000.0;
        if (sec >= 1.0) {
            emit fpsChanged(m_id, fpsCount / sec);
            fpsTimer.restart();
            fpsCount = 0;
        }
    }
}

// ============================================================
// CameraTile
// ============================================================
/**
 * 一路相机的画面卡片。
 * 结构：顶部一行（型号/序列号 + 实时帧率），下面整块是图像显示区。
 * 点击卡片任意位置会发出 clicked(id)，主窗口据此把它设为“当前相机”。
 */
CameraTile::CameraTile(int cameraId, const QString& title, QWidget* parent)
    : QFrame(parent), m_id(cameraId)
{
    setFrameShape(QFrame::StyledPanel);
    setMinimumSize(360, 260);   // 多路并排时的最小可读尺寸

    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(4, 4, 4, 4);
    lay->setSpacing(2);

    // ---------- 标题栏 ----------
    auto* head = new QHBoxLayout();
    m_titleLabel = new QLabel(title, this);
    m_titleLabel->setStyleSheet("color:#eee; font-weight:bold;");
    fpsLabel = new QLabel("-- fps", this);
    fpsLabel->setStyleSheet("color:#8a8a8a;");
    head->addWidget(m_titleLabel);
    head->addStretch();         // 帧率靠右显示
    head->addWidget(fpsLabel);
    lay->addLayout(head);

    // ---------- 图像显示区 ----------
    view = new QLabel(QStringLiteral("等待图像..."), this);
    view->setAlignment(Qt::AlignCenter);
    view->setStyleSheet("background:black; color:#666;");
    // Ignored 表示尺寸完全交给布局（随窗口缩放），不会被图片撑大
    view->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    lay->addWidget(view, 1);    // 拉伸因子 1：占满卡片剩余高度

    setActive(false);
}

/** 高亮当前选中的相机卡片（橙色边框）；其余卡片为灰色边框。 */
void CameraTile::setActive(bool active)
{
    setStyleSheet(active
        ? "CameraTile { background:#262626; border:2px solid #ffa726; border-radius:4px; }"
        : "CameraTile { background:#262626; border:2px solid #3a3a3a; border-radius:4px; }");
}

/** 更新卡片标题（例如相机重连后刷新显示信息）。 */
void CameraTile::setTitle(const QString& title)
{
    m_titleLabel->setText(title);
}

/** 鼠标左键点卡片 => 通知主窗口切换“当前相机”。 */
void CameraTile::mousePressEvent(QMouseEvent* event)
{
    if (event->button() == Qt::LeftButton)
        emit clicked(m_id);
    QFrame::mousePressEvent(event);   // 保留基类默认处理
}

// ============================================================
// 主窗口
// ============================================================
/**
 * 主窗口构造：搭界面 -> 建参数页 -> 枚举相机。
 * 构造阶段只枚举设备，不会自动打开相机（避免上电即占用设备）。
 */
MultiCameraWindow::MultiCameraWindow(QWidget* parent) : QMainWindow(parent)
{
    // cv::Mat 要跨线程通过信号传递，必须先注册成 Qt 元类型，否则排队连接会失败
    qRegisterMetaType<cv::Mat>("cv::Mat");

    setWindowTitle(QStringLiteral("多相机控制 - 海康 MVS"));
    resize(1500, 900);   // 默认 2 列预览，4 路时为 2x2 布局

    buildUi();
    buildTabs();
    enumDevices();
    updateActionState();
    statusBar()->showMessage(QStringLiteral("就绪"));
}

/** 析构时务必关闭所有相机：先停线程再关句柄，防止线程访问已销毁的句柄。 */
MultiCameraWindow::~MultiCameraWindow()
{
    closeAllCameras();
}

/**
 * 搭建主界面骨架。
 * 整体布局：左侧（设备表 + 当前相机条 + 预览网格 + 控制按钮） | 右侧（参数页 Tab）。
 * 这里只创建控件并连信号，控件初值由 refreshUi()/refreshInfo() 统一回填。
 */
void MultiCameraWindow::buildUi()
{
    auto* central = new QWidget;
    setCentralWidget(central);
    auto* root = new QHBoxLayout(central);

    // ============ 左侧：设备 + 预览 ============
    auto* left = new QVBoxLayout();

    // ---------- 设备管理按钮 ----------
    auto* devBar = new QHBoxLayout();
    auto* btnRefresh = new QPushButton(QStringLiteral("刷新设备"), this);
    m_btnOpenAll = new QPushButton(QStringLiteral("全部打开"), this);
    m_btnCloseAll = new QPushButton(QStringLiteral("全部关闭"), this);
    m_btnOpenAll->setEnabled(false);   // 未枚举到设备前不可点
    m_btnCloseAll->setEnabled(false);
    devBar->addWidget(btnRefresh);
    devBar->addWidget(m_btnOpenAll);
    devBar->addWidget(m_btnCloseAll);
    devBar->addStretch();
    left->addLayout(devBar);

    // ---------- 设备列表（型号 / 序列号 / IP）----------
    m_devTable = new QTableWidget(0, 3, this);
    m_devTable->setHorizontalHeaderLabels({QStringLiteral("型号"), QStringLiteral("序列号"), QStringLiteral("IP")});
    m_devTable->horizontalHeader()->setStretchLastSection(true);
    m_devTable->verticalHeader()->setVisible(false);        // 隐藏左侧行号
    m_devTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_devTable->setSelectionMode(QAbstractItemView::SingleSelection);
    m_devTable->setMaximumHeight(130);                      // 只占一小条，给预览留空间
    left->addWidget(m_devTable);

    // ---------- 当前相机选择条 ----------
    auto* curBar = new QHBoxLayout();
    curBar->addWidget(new QLabel(QStringLiteral("当前相机:"), this));
    m_cmbActive = new QComboBox(this);
    m_cmbActive->setMinimumWidth(220);
    m_labelCam = new QLabel(QStringLiteral("未选择"), this);
    curBar->addWidget(m_cmbActive);
    curBar->addWidget(m_labelCam, 1);    // 右侧显示型号/序列号/IP
    left->addLayout(curBar);

    // ---------- 预览网格 ----------
    // 卡片本身不建在这里，打开相机时按路数动态加入 m_grid
    m_previewHost = new QWidget(this);
    m_grid = new QGridLayout(m_previewHost);
    m_grid->setContentsMargins(0, 0, 0, 0);
    m_grid->setSpacing(6);
    left->addWidget(m_previewHost, 1);   // 拉伸因子 1：预览区吃掉剩余空间

    // ---------- 单路控制栏 ----------
    auto* hbox = new QHBoxLayout();
    auto* btnOpen = new QPushButton(QStringLiteral("打开所选"), this);
    auto* btnClose = new QPushButton(QStringLiteral("关闭所选"), this);
    m_btnShot = new QPushButton(QStringLiteral("单张拍摄"), this);
    m_btnSnap = new QPushButton(QStringLiteral("拍照"), this);
    m_btnRec = new QPushButton(QStringLiteral("开始录像"), this);
    // 这三个按钮都作用于“当前相机”，没有选中相机时禁用
    m_btnShot->setEnabled(false);
    m_btnSnap->setEnabled(false);
    m_btnRec->setEnabled(false);
    hbox->addWidget(btnOpen);
    hbox->addWidget(btnClose);
    hbox->addWidget(m_btnShot);
    hbox->addWidget(m_btnSnap);
    hbox->addWidget(m_btnRec);
    hbox->addSpacing(12);

    // 曝光滑条：100us ~ 50ms，改动即时下发到当前相机
    hbox->addWidget(new QLabel(QStringLiteral("曝光:"), this));
    m_slideExp = new QSlider(Qt::Horizontal, this);
    m_slideExp->setRange(100, 50000);
    m_slideExp->setValue(5000);
    m_slideExp->setMaximumWidth(170);
    m_labelExp = new QLabel(QStringLiteral("5000us"), this);
    hbox->addWidget(m_slideExp);
    hbox->addWidget(m_labelExp);

    // 增益滑条：0 ~ 16dB
    hbox->addSpacing(10);
    hbox->addWidget(new QLabel(QStringLiteral("增益:"), this));
    m_slideGain = new QSlider(Qt::Horizontal, this);
    m_slideGain->setRange(0, 16);
    m_slideGain->setValue(0);
    m_slideGain->setMaximumWidth(90);
    m_labelGain = new QLabel(QStringLiteral("0dB"), this);
    hbox->addWidget(m_slideGain);
    hbox->addWidget(m_labelGain);
    hbox->addStretch();
    left->addLayout(hbox);

    // ---------- 批量控制栏（作用于所有已打开相机）----------
    auto* batchBar = new QHBoxLayout();
    batchBar->addWidget(new QLabel(QStringLiteral("批量:"), this));
    m_btnSnapAll = new QPushButton(QStringLiteral("全部拍照"), this);
    m_btnTrigAll = new QPushButton(QStringLiteral("全部软触发"), this);
    m_btnApplyAll = new QPushButton(QStringLiteral("下发曝光/增益到全部"), this);
    m_btnSnapAll->setEnabled(false);
    m_btnTrigAll->setEnabled(false);
    m_btnApplyAll->setEnabled(false);
    batchBar->addWidget(m_btnSnapAll);
    batchBar->addWidget(m_btnTrigAll);
    batchBar->addWidget(m_btnApplyAll);
    batchBar->addStretch();
    left->addLayout(batchBar);

    // ---------- 状态行 ----------
    auto* statusRow = new QHBoxLayout();
    m_labelStatus = new QLabel(QStringLiteral("状态: 未连接"), this);
    m_labelCount = new QLabel(QStringLiteral("已打开 0/0"), this);
    statusRow->addWidget(m_labelStatus);
    statusRow->addStretch();
    statusRow->addWidget(m_labelCount);   // 右侧显示“已打开 x/y”
    left->addLayout(statusRow);

    root->addLayout(left, 1);

    // ---------- 右侧参数页 ----------
    // 页面内容在 buildTabs() 里创建；未选中相机时整块禁用
    m_tabs = new QTabWidget(this);
    m_tabs->setFixedWidth(400);
    m_tabs->setEnabled(false);
    root->addWidget(m_tabs);

    // ---------- 信号连接 ----------
    // 设备/会话操作
    connect(btnRefresh, &QPushButton::clicked, this, &MultiCameraWindow::onRefreshDevices);
    connect(btnOpen, &QPushButton::clicked, this, &MultiCameraWindow::onOpenSelected);
    connect(btnClose, &QPushButton::clicked, this, &MultiCameraWindow::onCloseSelected);
    connect(m_btnOpenAll, &QPushButton::clicked, this, &MultiCameraWindow::onOpenAll);
    connect(m_btnCloseAll, &QPushButton::clicked, this, &MultiCameraWindow::onCloseAll);
    // 单路动作
    connect(m_btnShot, &QPushButton::clicked, this, &MultiCameraWindow::onSingleShot);
    connect(m_btnSnap, &QPushButton::clicked, this, &MultiCameraWindow::onSnap);
    connect(m_btnRec, &QPushButton::clicked, this, &MultiCameraWindow::onRecord);
    // 批量动作
    connect(m_btnSnapAll, &QPushButton::clicked, this, &MultiCameraWindow::onSnapAll);
    connect(m_btnTrigAll, &QPushButton::clicked, this, &MultiCameraWindow::onSoftTriggerAll);
    connect(m_btnApplyAll, &QPushButton::clicked, this, &MultiCameraWindow::onApplyExpGainAll);
    // 曝光/增益滑条
    connect(m_slideExp, &QSlider::valueChanged, this, &MultiCameraWindow::onExp);
    connect(m_slideGain, &QSlider::valueChanged, this, &MultiCameraWindow::onGain);
    // 切换当前相机；双击设备行快速打开
    connect(m_cmbActive, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &MultiCameraWindow::onActiveChanged);
    connect(m_devTable, &QTableWidget::cellDoubleClicked,
            this, &MultiCameraWindow::onDeviceCellClicked);
}

/**
 * 创建右侧参数页（采集 / 曝光增益 / 触发 / 图像处理 / 传输设备）并连接信号。
 *
 * 所有参数控件都只作用于“当前相机”（m_active），切换相机时由 refreshUi()
 * 重新读取并回填。回填过程会触发控件的 valueChanged/currentIndexChanged，
 * 因此每个槽函数开头都用 `m_updating` 判断，避免“读参数”反而写成“改参数”。
 */
void MultiCameraWindow::buildTabs()
{
    // ---------- 采集参数 ----------
    auto* pageAcq = new QWidget;
    auto* f1 = new QFormLayout(pageAcq);

    // 分辨率/偏移：setKeyboardTracking(false) 让用户输完整个数字（回车/失焦）才触发一次，
    // 否则每敲一位都会停流-改参数-重启流，相机很容易卡顿。
    m_spinWidth = new QSpinBox;  m_spinWidth->setKeyboardTracking(false);
    m_spinHeight = new QSpinBox; m_spinHeight->setKeyboardTracking(false);
    m_spinOffX = new QSpinBox;   m_spinOffX->setKeyboardTracking(false);
    m_spinOffY = new QSpinBox;   m_spinOffY->setKeyboardTracking(false);
    f1->addRow(QStringLiteral("宽度"), m_spinWidth);
    f1->addRow(QStringLiteral("高度"), m_spinHeight);
    f1->addRow(QStringLiteral("水平偏移"), m_spinOffX);
    f1->addRow(QStringLiteral("垂直偏移"), m_spinOffY);
    // ROI 属于结构型参数，必须停流后再设置，见 applyStructural()
    auto* btnRoi = new QPushButton(QStringLiteral("应用分辨率"));
    f1->addRow(btnRoi);

    // Binning（像素合并）与 Decimation（抽像）互斥，开一个要把另一个恢复为 1x1
    m_cmbBin = new QComboBox;
    m_cmbBin->addItem(QStringLiteral("1x1"), 1);
    m_cmbBin->addItem(QStringLiteral("2x2"), 2);
    m_cmbBin->addItem(QStringLiteral("4x4"), 4);
    f1->addRow(QStringLiteral("Binning"), m_cmbBin);

    m_cmbDec = new QComboBox;
    m_cmbDec->addItem(QStringLiteral("1x1"), 1);
    m_cmbDec->addItem(QStringLiteral("2x2"), 2);
    m_cmbDec->addItem(QStringLiteral("4x4"), 4);
    f1->addRow(QStringLiteral("抽像"), m_cmbDec);

    // 镜像：水平/垂直翻转
    auto* mirror = new QWidget;
    auto* mirrorLay = new QHBoxLayout(mirror);
    mirrorLay->setContentsMargins(0, 0, 0, 0);
    m_chkRevX = new QCheckBox(QStringLiteral("水平"));
    m_chkRevY = new QCheckBox(QStringLiteral("垂直"));
    mirrorLay->addWidget(m_chkRevX);
    mirrorLay->addWidget(m_chkRevY);
    mirrorLay->addStretch();
    f1->addRow(QStringLiteral("镜像"), mirror);

    // 像素格式：选项不写死，打开相机后按相机实际支持列表动态填充
    m_cmbPixelFormat = new QComboBox;
    f1->addRow(QStringLiteral("像素格式"), m_cmbPixelFormat);

    // 帧率限制：不勾选时相机跑满硬件上限
    m_chkRateLimit = new QCheckBox(QStringLiteral("限制帧率"));
    f1->addRow(QStringLiteral("帧率控制"), m_chkRateLimit);
    m_spinRate = new QDoubleSpinBox;
    m_spinRate->setRange(0.1, 200.0);
    m_spinRate->setDecimals(1);
    m_spinRate->setSingleStep(1.0);
    m_spinRate->setKeyboardTracking(false);
    m_spinRate->setEnabled(false);   // 仅勾选“限制帧率”后才可编辑
    f1->addRow(QStringLiteral("帧率(fps)"), m_spinRate);

    m_tabs->addTab(pageAcq, QStringLiteral("采集"));

    // ---------- 曝光/增益/白平衡 ----------
    auto* pageExp = new QWidget;
    auto* f2 = new QFormLayout(pageExp);

    // 自动曝光/增益：0=关闭（手动滑条生效） 1=一次 2=连续
    m_cmbExpAuto = new QComboBox;
    m_cmbExpAuto->addItem(QStringLiteral("关闭"), 0);
    m_cmbExpAuto->addItem(QStringLiteral("一次"), 1);
    m_cmbExpAuto->addItem(QStringLiteral("连续"), 2);
    f2->addRow(QStringLiteral("自动曝光"), m_cmbExpAuto);

    m_cmbGainAuto = new QComboBox;
    m_cmbGainAuto->addItem(QStringLiteral("关闭"), 0);
    m_cmbGainAuto->addItem(QStringLiteral("一次"), 1);
    m_cmbGainAuto->addItem(QStringLiteral("连续"), 2);
    f2->addRow(QStringLiteral("自动增益"), m_cmbGainAuto);

    // 白平衡自动模式：注意海康的枚举顺序与曝光/增益不同（1=连续，2=一次）
    m_cmbBalanceAuto = new QComboBox;
    m_cmbBalanceAuto->addItem(QStringLiteral("关闭"), 0);
    m_cmbBalanceAuto->addItem(QStringLiteral("连续"), 1);
    m_cmbBalanceAuto->addItem(QStringLiteral("一次"), 2);
    f2->addRow(QStringLiteral("自动白平衡"), m_cmbBalanceAuto);

    // 白平衡比例：先选 R/G/B 通道，再设该通道的比例值
    auto* awb = new QWidget;
    auto* awbLay = new QHBoxLayout(awb);
    awbLay->setContentsMargins(0, 0, 0, 0);
    m_cmbBalanceSel = new QComboBox;
    m_cmbBalanceSel->addItem(QStringLiteral("红"), 0);
    m_cmbBalanceSel->addItem(QStringLiteral("绿"), 1);
    m_cmbBalanceSel->addItem(QStringLiteral("蓝"), 2);
    m_spinBalance = new QSpinBox;
    m_spinBalance->setRange(1, 16376);
    m_spinBalance->setKeyboardTracking(false);
    awbLay->addWidget(m_cmbBalanceSel);
    awbLay->addWidget(m_spinBalance);
    f2->addRow(QStringLiteral("白平衡比例"), awb);

    // 一键白平衡：内部就是把 BalanceWhiteAuto 设成 Once，让相机算一次
    auto* btnAwb = new QPushButton(QStringLiteral("一键白平衡"));
    f2->addRow(btnAwb);

    m_tabs->addTab(pageExp, QStringLiteral("曝光/增益"));

    // ---------- 触发 ----------
    auto* pageTrig = new QWidget;
    auto* f3 = new QFormLayout(pageTrig);

    // 0=连续采集（相机自己出图） 1=触发模式（等触发信号才出一帧）
    m_cmbTrigMode = new QComboBox;
    m_cmbTrigMode->addItem(QStringLiteral("连续采集"), 0);
    m_cmbTrigMode->addItem(QStringLiteral("触发模式"), 1);
    f3->addRow(QStringLiteral("触发模式"), m_cmbTrigMode);

    // 触发源列表按相机支持项动态填充，Software 对应枚举值 7
    m_cmbTrigSrc = new QComboBox;
    f3->addRow(QStringLiteral("触发源"), m_cmbTrigSrc);

    m_spinTrigDelay = new QDoubleSpinBox;
    m_spinTrigDelay->setRange(0, 2000000);
    m_spinTrigDelay->setDecimals(1);
    m_spinTrigDelay->setSingleStep(10);
    m_spinTrigDelay->setKeyboardTracking(false);
    f3->addRow(QStringLiteral("触发延时(us)"), m_spinTrigDelay);

    // 触发缓存：把触发期间到达的帧缓存起来，避免丢帧
    m_chkTrigCache = new QCheckBox(QStringLiteral("触发缓存"));
    f3->addRow(QString(), m_chkTrigCache);

    // 只有“触发模式 + 软件触发源”时才允许点这个按钮，状态由 refreshUi()/槽函数维护
    m_btnSoftTrig = new QPushButton(QStringLiteral("软件触发"));
    m_btnSoftTrig->setEnabled(false);
    f3->addRow(m_btnSoftTrig);

    m_tabs->addTab(pageTrig, QStringLiteral("触发"));

    // ---------- 图像处理 ----------
    auto* pageImg = new QWidget;
    auto* f4 = new QFormLayout(pageImg);

    // Gamma：勾选启用后才允许改数值
    m_chkGamma = new QCheckBox(QStringLiteral("启用"));
    f4->addRow(QStringLiteral("Gamma"), m_chkGamma);
    m_spinGamma = new QDoubleSpinBox;
    m_spinGamma->setRange(0, 4);
    m_spinGamma->setDecimals(2);
    m_spinGamma->setSingleStep(0.05);
    m_spinGamma->setKeyboardTracking(false);
    m_spinGamma->setEnabled(false);
    f4->addRow(QStringLiteral("Gamma值"), m_spinGamma);

    // 黑电平：用来扣除暗电流偏置
    m_chkBlack = new QCheckBox(QStringLiteral("启用"));
    f4->addRow(QStringLiteral("黑电平"), m_chkBlack);
    m_spinBlack = new QSpinBox;
    m_spinBlack->setRange(0, 4095);
    m_spinBlack->setKeyboardTracking(false);
    m_spinBlack->setEnabled(false);
    f4->addRow(QStringLiteral("黑电平值"), m_spinBlack);

    m_tabs->addTab(pageImg, QStringLiteral("图像处理"));

    // ---------- 传输/设备 ----------
    auto* pageDev = new QWidget;
    auto* f5 = new QFormLayout(pageDev);

    // 包大小：GigE 相机建议改大（如 8192+）以降低包数量，需交换机也开巨帧；
    // 改包大小属于结构型参数，会重启取流。
    auto* pktRow = new QWidget;
    auto* pktLay = new QHBoxLayout(pktRow);
    pktLay->setContentsMargins(0, 0, 0, 0);
    m_spinPacket = new QSpinBox;
    m_spinPacket->setRange(220, 9156);
    m_spinPacket->setSingleStep(4);
    auto* btnPacket = new QPushButton(QStringLiteral("应用"));
    pktLay->addWidget(m_spinPacket);
    pktLay->addWidget(btnPacket);
    f5->addRow(QStringLiteral("包大小(B)"), pktRow);

    // 包间隔：多相机抢同一网口时调大可以缓解丢包
    auto* scpdRow = new QWidget;
    auto* scpdLay = new QHBoxLayout(scpdRow);
    scpdLay->setContentsMargins(0, 0, 0, 0);
    m_spinScpd = new QSpinBox;
    m_spinScpd->setRange(0, 1000000);
    auto* btnScpd = new QPushButton(QStringLiteral("应用"));
    scpdLay->addWidget(m_spinScpd);
    scpdLay->addWidget(btnScpd);
    f5->addRow(QStringLiteral("包间隔"), scpdRow);

    // 设备信息（型号/序列号/IP/温度），按需刷新
    m_labelInfo = new QLabel(QStringLiteral("--"));
    m_labelInfo->setTextFormat(Qt::RichText);
    m_labelInfo->setWordWrap(true);
    f5->addRow(m_labelInfo);
    auto* btnInfo = new QPushButton(QStringLiteral("刷新信息"));
    f5->addRow(btnInfo);

    // 用户参数组：把当前参数存进相机内部组，或加载某组
    m_cmbUserSet = new QComboBox;
    m_cmbUserSet->addItem(QStringLiteral("默认组"), 0);
    for (int i = 1; i <= 3; ++i)
        m_cmbUserSet->addItem(QStringLiteral("用户组%1").arg(i), i);
    f5->addRow(QStringLiteral("用户参数组"), m_cmbUserSet);

    auto* setRow = new QWidget;
    auto* setLay = new QHBoxLayout(setRow);
    setLay->setContentsMargins(0, 0, 0, 0);
    auto* btnSaveSet = new QPushButton(QStringLiteral("保存当前参数"));
    auto* btnLoadSet = new QPushButton(QStringLiteral("加载该组"));
    setLay->addWidget(btnSaveSet);
    setLay->addWidget(btnLoadSet);
    f5->addRow(setRow);

    // 上电默认组：相机重新上电后自动加载这一组参数
    m_cmbUserSetDefault = new QComboBox;
    m_cmbUserSetDefault->addItem(QStringLiteral("默认组"), 0);
    for (int i = 1; i <= 3; ++i)
        m_cmbUserSetDefault->addItem(QStringLiteral("用户组%1").arg(i), i);
    f5->addRow(QStringLiteral("上电默认组"), m_cmbUserSetDefault);

    m_tabs->addTab(pageDev, QStringLiteral("传输/设备"));

    // ============ 参数页信号（作用于当前相机）============
    // 这些 lambda 都遵循同一套路：
    //   1) activeOpen() 判断当前是否有打开且可用的相机；
    //   2) m_updating 判断是不是 refreshUi() 正在回填控件（是则忽略，避免死循环）；
    //   3) 写节点后调用 report() 汇报错误，必要时 refreshUi() 重新读取真实值。
    // 凡是会改变图像尺寸/数据格式的“结构型参数”，都走 applyStructural（先停流再写）。

    // ROI（宽/高/偏移）：必须停流后再写，否则相机会拒绝或直接断流
    connect(btnRoi, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        applyStructural([this] {
            report(setIntNode("Width", m_spinWidth->value()), QStringLiteral("设置宽度"));
            report(setIntNode("Height", m_spinHeight->value()), QStringLiteral("设置高度"));
            report(setIntNode("OffsetX", m_spinOffX->value()), QStringLiteral("设置水平偏移"));
            report(setIntNode("OffsetY", m_spinOffY->value()), QStringLiteral("设置垂直偏移"));
        });
        refreshUi();   // 相机可能自动修正参数，重新读回真实值
    });

    // Binning：开 Binning 时把抽像复位为 1x1（两者互斥）
    connect(m_cmbBin, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const int v = m_cmbBin->currentData().toInt();
        applyStructural([this, v] {
            report(setEnumNode("BinningHorizontal", v), QStringLiteral("设置Binning"));
            report(setEnumNode("BinningVertical", v), QStringLiteral("设置Binning"));
            if (v > 1) {
                setEnumNode("DecimationHorizontal", 1);
                setEnumNode("DecimationVertical", 1);
            }
        });
        refreshUi();
    });

    // 抽像：开抽像时把 Binning 复位为 1x1（两者互斥）
    connect(m_cmbDec, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const int v = m_cmbDec->currentData().toInt();
        applyStructural([this, v] {
            report(setEnumNode("DecimationHorizontal", v), QStringLiteral("设置抽像"));
            report(setEnumNode("DecimationVertical", v), QStringLiteral("设置抽像"));
            if (v > 1) {
                setEnumNode("BinningHorizontal", 1);
                setEnumNode("BinningVertical", 1);
            }
        });
        refreshUi();
    });

    // 镜像：布尔节点，不需要停流
    connect(m_chkRevX, &QCheckBox::toggled, this, [this](bool on) {
        if (!activeOpen() || m_updating) return;
        report(setBoolNode("ReverseX", on), QStringLiteral("水平镜像"));
    });
    connect(m_chkRevY, &QCheckBox::toggled, this, [this](bool on) {
        if (!activeOpen() || m_updating) return;
        report(setBoolNode("ReverseY", on), QStringLiteral("垂直镜像"));
    });

    // 像素格式会改变每帧数据布局，属于结构型参数，切完要重新读回
    connect(m_cmbPixelFormat, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const unsigned v = m_cmbPixelFormat->currentData().toUInt();
        applyStructural([this, v] { report(setEnumNode("PixelFormat", v), QStringLiteral("设置像素格式")); });
        refreshUi();
    });

    // 帧率限制：勾选时使能节点并把滑条值写进去，同时放开输入框
    connect(m_chkRateLimit, &QCheckBox::toggled, this, [this](bool on) {
        if (!activeOpen() || m_updating) return;
        report(setBoolNode("AcquisitionFrameRateEnable", on), QStringLiteral("帧率限制"));
        if (on)
            report(setFloatNode("AcquisitionFrameRate", static_cast<float>(m_spinRate->value())), QStringLiteral("设置帧率"));
        m_spinRate->setEnabled(on);
    });
    connect(m_spinRate, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double v) {
        if (!activeOpen() || m_updating || !m_chkRateLimit->isChecked()) return;
        report(setFloatNode("AcquisitionFrameRate", static_cast<float>(v)), QStringLiteral("设置帧率"));
    });

    // 自动曝光/增益：只有“关闭”时手动曝光/增益滑条才可用
    connect(m_cmbExpAuto, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const int v = m_cmbExpAuto->currentData().toInt();
        report(setEnumNode("ExposureAuto", v), QStringLiteral("自动曝光"));
        m_slideExp->setEnabled(v == 0);
    });
    connect(m_cmbGainAuto, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const int v = m_cmbGainAuto->currentData().toInt();
        report(setEnumNode("GainAuto", v), QStringLiteral("自动增益"));
        m_slideGain->setEnabled(v == 0);
    });

    // 自动白平衡：用字符串写（Off/Continuous/Once），避免手写枚举值出错
    connect(m_cmbBalanceAuto, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const int v = m_cmbBalanceAuto->currentData().toInt();
        const char* s = (v == 0) ? "Off" : (v == 1 ? "Continuous" : "Once");
        report(setEnumStr("BalanceWhiteAuto", s), QStringLiteral("自动白平衡"));
    });
    connect(btnAwb, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        report(setEnumStr("BalanceWhiteAuto", "Once"), QStringLiteral("一键白平衡"));
    });

    // 切换 R/G/B 通道后，BalanceRatio 节点的范围/当前值会变，需要重新读一次
    connect(m_cmbBalanceSel, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        report(setEnumNode("BalanceRatioSelector", m_cmbBalanceSel->currentData().toUInt()), QStringLiteral("白平衡通道"));
        MVCC_INTVALUE_EX iv = {0};
        if (MV_CC_GetIntValueEx(activeHandle(), "BalanceRatio", &iv) == MV_OK) {
            QSignalBlocker b(m_spinBalance);   // 回填时不触发 valueChanged，防止把值再写一遍
            m_spinBalance->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
            m_spinBalance->setValue(static_cast<int>(iv.nCurValue));
        }
    });
    connect(m_spinBalance, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int v) {
        if (!activeOpen() || m_updating) return;
        // 每次都先选通道再写比例：比例节点是“按当前通道”生效的
        report(setEnumNode("BalanceRatioSelector", m_cmbBalanceSel->currentData().toUInt()), QStringLiteral("白平衡通道"));
        report(setIntNode("BalanceRatio", v), QStringLiteral("白平衡比例"));
    });

    // 触发模式：切到触发模式（1）后才允许点“软件触发”
    connect(m_cmbTrigMode, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        const int v = m_cmbTrigMode->currentData().toInt();
        report(setEnumNode("TriggerMode", v), QStringLiteral("触发模式"));
        m_btnSoftTrig->setEnabled(v == 1);
    });
    connect(m_cmbTrigSrc, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        report(setEnumNode("TriggerSource", m_cmbTrigSrc->currentData().toUInt()), QStringLiteral("触发源"));
    });
    connect(m_spinTrigDelay, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double v) {
        if (!activeOpen() || m_updating) return;
        report(setFloatNode("TriggerDelay", static_cast<float>(v)), QStringLiteral("触发延时"));
    });
    connect(m_chkTrigCache, &QCheckBox::toggled, this, [this](bool on) {
        if (!activeOpen() || m_updating) return;
        report(setBoolNode("TriggerCacheEnable", on), QStringLiteral("触发缓存"));
    });
    // 软件触发：TriggerSoftware 是“命令型”节点，执行一次就发一次触发
    connect(m_btnSoftTrig, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        report(runCommand("TriggerSoftware"), QStringLiteral("软件触发"));
    });

    // Gamma / 黑电平：启用开关与数值分开写
    connect(m_chkGamma, &QCheckBox::toggled, this, [this](bool on) {
        if (!activeOpen() || m_updating) return;
        report(setBoolNode("GammaEnable", on), QStringLiteral("Gamma开关"));
        m_spinGamma->setEnabled(on);
    });
    connect(m_spinGamma, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double v) {
        if (!activeOpen() || m_updating) return;
        report(setFloatNode("Gamma", static_cast<float>(v)), QStringLiteral("Gamma"));
    });
    connect(m_chkBlack, &QCheckBox::toggled, this, [this](bool on) {
        if (!activeOpen() || m_updating) return;
        report(setBoolNode("BlackLevelEnable", on), QStringLiteral("黑电平开关"));
        m_spinBlack->setEnabled(on);
    });
    connect(m_spinBlack, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int v) {
        if (!activeOpen() || m_updating) return;
        report(setIntNode("BlackLevel", v), QStringLiteral("黑电平"));
    });

    // 网络传输参数：改完要重新开始采集才生效，所以走 applyStructural
    connect(btnPacket, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        applyStructural([this] { report(setIntNode("GevSCPSPacketSize", m_spinPacket->value()), QStringLiteral("设置包大小")); });
        refreshUi();
    });
    connect(btnScpd, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        applyStructural([this] { report(setIntNode("GevSCPD", m_spinScpd->value()), QStringLiteral("设置包间隔")); });
        refreshUi();
    });
    connect(btnInfo, &QPushButton::clicked, this, [this] { refreshInfo(); });

    // 用户参数组：保存 = 选中某组后执行 UserSetSave；加载 = 选中后执行 UserSetLoad
    connect(btnSaveSet, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        report(setEnumNode("UserSetSelector", m_cmbUserSet->currentData().toUInt()), QStringLiteral("选择用户组"));
        report(runCommand("UserSetSave"), QStringLiteral("保存用户组"));
    });
    connect(btnLoadSet, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        // 加载参数组会整体改写相机参数（含分辨率/格式），必须停流后再加载
        applyStructural([this] {
            report(setEnumNode("UserSetSelector", m_cmbUserSet->currentData().toUInt()), QStringLiteral("选择用户组"));
            report(runCommand("UserSetLoad"), QStringLiteral("加载用户组"));
        });
        refreshUi();
    });
    connect(m_cmbUserSetDefault, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        report(setEnumNode("UserSetDefault", m_cmbUserSetDefault->currentData().toUInt()), QStringLiteral("上电默认组"));
    });
}

// ============================================================
// 设备 / 会话管理
// ============================================================
/**
 * 枚举当前在线的 GigE / USB3 相机，并刷新设备表。
 * 相机可能同时挂在多个网卡/协议上被重复枚举，这里按“序列号（无序列号则型号+IP）”去重，
 * 保证一台物理相机在列表里只出现一行。
 */
void MultiCameraWindow::enumDevices()
{
    memset(&m_devList, 0, sizeof(m_devList));
    int ret = MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &m_devList);
    if (ret != MV_OK) {
        m_labelStatus->setText(QStringLiteral("枚举失败 错误码: 0x%1")
            .arg(static_cast<unsigned>(ret), 0, 16));
        return;
    }
    // 同一台相机可能被多个网卡/协议重复枚举，按 序列号+型号 去重
    m_deviceRows.clear();
    QSet<QString> seen;
    for (unsigned i = 0; i < m_devList.nDeviceNum; ++i) {
        const int idx = static_cast<int>(i);
        const QString serial = deviceSerial(idx);
        // 没有序列号的设备（部分 USB 相机）退化为“型号+IP”作唯一键
        const QString key = serial.isEmpty()
            ? deviceModel(idx) + "|" + deviceIp(idx)
            : serial;
        if (seen.contains(key)) continue;
        seen.insert(key);
        m_deviceRows.push_back(idx);   // 保存“行 -> 枚举索引”的映射
    }

    refreshDeviceTable();
    m_labelCount->setText(QStringLiteral("已打开 0/%1").arg(m_deviceRows.size()));
}

/** 把去重后的设备列表写进表格；设备信息只读，不允许用户编辑。 */
void MultiCameraWindow::refreshDeviceTable()
{
    m_devTable->setRowCount(static_cast<int>(m_deviceRows.size()));
    for (size_t row = 0; row < m_deviceRows.size(); ++row) {
        const int devIdx = m_deviceRows[row];

        auto* itemModel = new QTableWidgetItem(deviceModel(devIdx));
        auto* itemSerial = new QTableWidgetItem(deviceSerial(devIdx));
        auto* itemIp = new QTableWidgetItem(deviceIp(devIdx));
        itemModel->setFlags(itemModel->flags() & ~Qt::ItemIsEditable);
        itemSerial->setFlags(itemSerial->flags() & ~Qt::ItemIsEditable);
        itemIp->setFlags(itemIp->flags() & ~Qt::ItemIsEditable);
        m_devTable->setItem(static_cast<int>(row), 0, itemModel);
        m_devTable->setItem(static_cast<int>(row), 1, itemSerial);
        m_devTable->setItem(static_cast<int>(row), 2, itemIp);
    }
    if (!m_deviceRows.empty())
        m_devTable->selectRow(0);   // 默认选中第一台，方便直接点“打开所选”
}

/** 取指定枚举索引的相机型号名（GigE/USB 的信息结构体不同，要分别取）。 */
QString MultiCameraWindow::deviceModel(int index) const
{
    if (index < 0 || index >= static_cast<int>(m_devList.nDeviceNum)) return QString();
    MV_CC_DEVICE_INFO* dev = m_devList.pDeviceInfo[index];
    if (dev->nTLayerType == MV_GIGE_DEVICE)
        return QString::fromLocal8Bit(reinterpret_cast<const char*>(dev->SpecialInfo.stGigEInfo.chModelName));
    if (dev->nTLayerType == MV_USB_DEVICE)
        return QString::fromLocal8Bit(reinterpret_cast<const char*>(dev->SpecialInfo.stUsb3VInfo.chModelName));
    return QStringLiteral("未知");
}

/** 取序列号：多相机场景下用它区分同一型号的不同设备。 */
QString MultiCameraWindow::deviceSerial(int index) const
{
    if (index < 0 || index >= static_cast<int>(m_devList.nDeviceNum)) return QString();
    MV_CC_DEVICE_INFO* dev = m_devList.pDeviceInfo[index];
    if (dev->nTLayerType == MV_GIGE_DEVICE)
        return QString::fromLocal8Bit(reinterpret_cast<const char*>(dev->SpecialInfo.stGigEInfo.chSerialNumber));
    if (dev->nTLayerType == MV_USB_DEVICE)
        return QString::fromLocal8Bit(reinterpret_cast<const char*>(dev->SpecialInfo.stUsb3VInfo.chSerialNumber));
    return QString();
}

/** 取 IP：GigE 相机把 32 位整数拆成点分十进制；USB 相机统一显示 "USB"。 */
QString MultiCameraWindow::deviceIp(int index) const
{
    if (index < 0 || index >= static_cast<int>(m_devList.nDeviceNum)) return QString();
    MV_CC_DEVICE_INFO* dev = m_devList.pDeviceInfo[index];
    if (dev->nTLayerType != MV_GIGE_DEVICE) return QStringLiteral("USB");
    const unsigned int u = dev->SpecialInfo.stGigEInfo.nCurrentIp;
    return QString("%1.%2.%3.%4")
        .arg((u >> 24) & 0xff).arg((u >> 16) & 0xff)
        .arg((u >> 8) & 0xff).arg(u & 0xff);
}

/**
 * 打开一台相机。
 * 步骤：创建句柄 -> 独占打开设备 -> 写一组安全的默认参数 -> 开始取流 ->
 *       创建画面卡片 -> 加入会话列表 -> 启动该相机的采集线程。
 * 每一步失败都会把错误码写到状态栏并回滚已申请的资源，不会留下半开状态。
 */
void MultiCameraWindow::openCamera(int deviceIndex)
{
    if (deviceIndex < 0 || deviceIndex >= static_cast<int>(m_devList.nDeviceNum)) return;
    if (findSessionByDevice(deviceIndex)) return;   // 已打开

    // 一个 CameraSession 对应一台相机：句柄、线程、画面、录像器都挂在它上面
    auto cs = std::make_unique<CameraSession>();
    cs->id = m_nextId++;               // 会话 id 自增，用于信号里区分是哪一路
    cs->deviceIndex = deviceIndex;
    cs->model = deviceModel(deviceIndex);
    cs->serial = deviceSerial(deviceIndex);
    cs->ip = deviceIp(deviceIndex);

    void* handle = nullptr;
    int ret = MV_CC_CreateHandle(&handle, m_devList.pDeviceInfo[deviceIndex]);
    if (ret != MV_OK) {
        m_labelStatus->setText(QStringLiteral("创建句柄失败: 0x%1")
            .arg(static_cast<unsigned>(ret), 0, 16));
        return;
    }
    // 独占模式：同一台相机同一时间只能被一个句柄占用（MVS 客户端开着会打开失败）
    ret = MV_CC_OpenDevice(handle, MV_ACCESS_Exclusive, 0);
    if (ret != MV_OK) {
        MV_CC_DestroyHandle(handle);   // 打开失败要销毁句柄，否则下次可能创建失败
        m_labelStatus->setText(
            QStringLiteral("打开失败: 0x%1 (检查相机IP是否冲突/MVS客户端是否占用)")
                .arg(static_cast<unsigned>(ret), 0, 16));
        return;
    }

    // ---------- 默认参数 ----------
    MV_CC_SetIntValue(handle, "GevHeartbeatTimeout", 3000);          // GigE 心跳超时(ms)，断网时相机会自动释放
    MV_CC_SetEnumValue(handle, "TriggerMode", 0);                    // 默认连续采集，不用等触发
    MV_CC_SetEnumValue(handle, "ExposureAuto", 0);                   // 关自动曝光，改用固定曝光
    MV_CC_SetEnumValue(handle, "GainAuto", 0);                       // 关自动增益
    MV_CC_SetBoolValue(handle, "AcquisitionFrameRateEnable", false); // 不限制帧率，跑满硬件能力
    MV_CC_SetFloatValue(handle, "ExposureTime", 5000.0f);            // 5ms，室内常见亮度下的安全值
    MV_CC_SetFloatValue(handle, "Gain", 0.0f);

    // 开始取流：成功后采集线程才能取到图像缓冲
    ret = MV_CC_StartGrabbing(handle);
    if (ret != MV_OK) {
        MV_CC_CloseDevice(handle);
        MV_CC_DestroyHandle(handle);
        m_labelStatus->setText(QStringLiteral("开始采集失败: 0x%1")
            .arg(static_cast<unsigned>(ret), 0, 16));
        return;
    }

    cs->cam = handle;
    cs->open = true;

    // ---------- 画面卡片 ----------
    const QString title = QString("%1  %2").arg(cs->model, cs->serial);
    cs->tile = new CameraTile(cs->id, title, m_previewHost);
    // 点卡片 -> 切换“当前相机”（参数页跟着切）
    connect(cs->tile, &CameraTile::clicked, this, [this](int id) {
        selectCamera(findSessionById(id));
    });

    m_cams.push_back(std::move(cs));
    reflowTiles();                     // 按新路数重排预览网格

    startGrabThread(m_cams.back().get());
    refreshActiveCombo();

    m_labelStatus->setText(QStringLiteral("已打开: %1").arg(title));
    updateActionState();

    // 打开后自动设为当前相机，便于立即调参
    selectCamera(m_cams.back().get());
}

/**
 * 关闭一台相机并释放全部资源。
 * 顺序很重要：先停采集线程（等待其真正退出）再停流/关句柄，
 * 否则线程可能访问已经销毁的句柄而崩溃。
 */
void MultiCameraWindow::closeCamera(CameraSession* cs)
{
    if (!cs) return;

    stopGrabThread(cs);   // 内部会 stop + wait，确保线程已退出

    // 若还在录像先收尾，避免 mp4 文件损坏/句柄泄漏
    if (cs->writer) {
        cs->writer->release();
        delete cs->writer;
        cs->writer = nullptr;
    }
    cs->recording = false;

    // 停流 -> 关设备 -> 销毁句柄，三步都不能省
    if (cs->cam) {
        MV_CC_StopGrabbing(cs->cam);
        MV_CC_CloseDevice(cs->cam);
        MV_CC_DestroyHandle(cs->cam);
        cs->cam = nullptr;
    }
    {
        // 清掉缓存帧：加锁是因为采集线程/界面线程都可能同时读写
        std::lock_guard<std::mutex> lock(cs->mutex);
        cs->last = cv::Mat();
    }
    cs->open = false;

    // 如果关的正好是当前相机，把右侧参数页和单路按钮一起复位
    if (cs == m_active) {
        m_active = nullptr;
        m_labelCam->setText(QStringLiteral("未选择"));
        m_btnShot->setEnabled(false);
        m_btnSnap->setEnabled(false);
        m_btnRec->setEnabled(false);
        m_tabs->setEnabled(false);
        m_btnSoftTrig->setEnabled(false);
    }

    // 移除画面卡片
    if (cs->tile) {
        delete cs->tile;
        cs->tile = nullptr;
    }

    // 从会话列表里删掉这一路（unique_ptr 析构释放 CameraSession）
    auto it = std::find_if(m_cams.begin(), m_cams.end(),
                           [cs](const std::unique_ptr<CameraSession>& c) { return c.get() == cs; });
    if (it != m_cams.end())
        m_cams.erase(it);

    reflowTiles();          // 重新排布剩余相机
    refreshActiveCombo();   // 刷新当前相机下拉框
    updateActionState();
}

/** 关闭全部相机（窗口析构时也会走这里）。循环取 front 直到列表为空。 */
void MultiCameraWindow::closeAllCameras()
{
    while (!m_cams.empty())
        closeCamera(m_cams.front().get());   // closeCamera 内部会 erase 掉当前项
}

/**
 * 为一路相机启动采集线程。
 * 线程对象以主窗口为 parent，但仍在 stopGrabThread 里手动 delete，
 * 以保证“线程完全退出”之后才销毁，避免 Qt 警告 "QThread: Destroyed while thread is still running"。
 */
void MultiCameraWindow::startGrabThread(CameraSession* cs)
{
    cs->grab = new GrabThread(cs->id, cs->cam, this);
    // 跨线程信号：frameReady 由线程发出，onFrameReady 在主线程执行（Qt 自动排队）
    connect(cs->grab, &GrabThread::frameReady, this, &MultiCameraWindow::onFrameReady);
    connect(cs->grab, &GrabThread::fpsChanged, this, &MultiCameraWindow::onFps);
    cs->grab->start();
}

/** 停止并回收采集线程：先请求停止，再 wait() 等它真正退出，最后 delete。 */
void MultiCameraWindow::stopGrabThread(CameraSession* cs)
{
    if (!cs->grab) return;
    cs->grab->stop();
    cs->grab->wait();
    delete cs->grab;
    cs->grab = nullptr;
}

/** 按会话 id 找相机（信号里只带 id，需要再映射回对象）。 */
CameraSession* MultiCameraWindow::findSessionById(int id)
{
    for (auto& c : m_cams)
        if (c->id == id) return c.get();
    return nullptr;
}

/** 按设备枚举索引找相机，用来判断“这台设备是否已经打开”。 */
CameraSession* MultiCameraWindow::findSessionByDevice(int deviceIndex) const
{
    for (const auto& c : m_cams)
        if (c->deviceIndex == deviceIndex) return c.get();
    return nullptr;
}

/** 当前相机的 SDK 句柄；未选中时返回 nullptr（所有写节点函数都会先判空）。 */
void* MultiCameraWindow::activeHandle() const
{
    return m_active ? m_active->cam : nullptr;
}

/** 当前相机是否处于“已打开且句柄有效”状态。 */
bool MultiCameraWindow::activeOpen() const
{
    return m_active && m_active->open && m_active->cam;
}

/**
 * 按当前已打开的相机路数重排预览网格。
 * 规则：1 路占满整行；多路时固定 2 列（4 路正好 2x2，3 路是 2+1）。
 * 行列都设置 stretch，让所有卡片均匀填满预览区。
 */
void MultiCameraWindow::reflowTiles()
{
    // 清理网格，重新按 2 列排布
    while (QLayoutItem* item = m_grid->takeAt(0)) {
        delete item;   // 只删布局项，不移除/销毁 tile 本身（tile 归属 CameraSession）
    }
    const int cols = (m_cams.size() > 1) ? 2 : 1;
    for (size_t i = 0; i < m_cams.size(); ++i) {
        m_grid->addWidget(m_cams[i]->tile,
                          static_cast<int>(i / cols), static_cast<int>(i % cols));
    }
    // 让所有已用到的行列均匀填满预览区
    for (int r = 0; r < m_grid->rowCount(); ++r)
        m_grid->setRowStretch(r, 1);
    for (int c = 0; c < m_grid->columnCount(); ++c)
        m_grid->setColumnStretch(c, 1);
}

/** 重建“当前相机”下拉框：每项显示 型号+序列号，itemData 存会话 id。 */
void MultiCameraWindow::refreshActiveCombo()
{
    QSignalBlocker b(m_cmbActive);   // 避免 clear/addItem 触发 onActiveChanged
    m_cmbActive->clear();
    for (const auto& c : m_cams) {
        m_cmbActive->addItem(QString("%1  %2").arg(c->model, c->serial), c->id);
    }
    if (m_active) {
        const int idx = m_cmbActive->findData(m_active->id);
        if (idx >= 0) m_cmbActive->setCurrentIndex(idx);
    }
}

/**
 * 把某一路相机设为“当前相机”。
 * 参数页、曝光/增益滑条、录像按钮都只作用于当前相机，
 * 所以切换时要把卡片高亮、下拉框、标签、按钮状态、参数页全部同步一遍。
 */
void MultiCameraWindow::selectCamera(CameraSession* cs)
{
    if (!cs) return;
    m_active = cs;

    // 只有当前卡片高亮
    for (auto& c : m_cams)
        if (c->tile) c->tile->setActive(c.get() == cs);

    QSignalBlocker b(m_cmbActive);
    const int idx = m_cmbActive->findData(cs->id);
    if (idx >= 0) m_cmbActive->setCurrentIndex(idx);

    m_labelCam->setText(QStringLiteral("%1  %2  [%3]").arg(cs->model, cs->serial, cs->ip));
    m_btnShot->setEnabled(true);
    m_btnSnap->setEnabled(true);
    m_btnRec->setEnabled(true);
    m_btnRec->setText(cs->recording ? QStringLiteral("停止录像") : QStringLiteral("开始录像"));
    m_tabs->setEnabled(true);
    // 软件触发按钮只在“触发模式 + 软件触发源”下可用
    if (m_btnSoftTrig) m_btnSoftTrig->setEnabled(
        m_cmbTrigMode && m_cmbTrigMode->currentData().toInt() == 1);

    refreshUi();     // 读回该相机当前参数
    refreshInfo();   // 读回型号/序列号/IP/温度
}

/** 根据“已打开/总数”刷新各按钮的可用状态和计数标签。 */
void MultiCameraWindow::updateActionState()
{
    const int total = static_cast<int>(m_deviceRows.size());
    const int opened = static_cast<int>(m_cams.size());
    const bool anyOpen = opened > 0;
    const bool anyClosed = opened < total;   // 还有没打开的 -> 允许“全部打开”

    m_btnOpenAll->setEnabled(anyClosed && total > 0);
    m_btnCloseAll->setEnabled(anyOpen);
    m_btnSnapAll->setEnabled(anyOpen);
    m_btnTrigAll->setEnabled(anyOpen);
    m_btnApplyAll->setEnabled(anyOpen);
    m_labelCount->setText(QStringLiteral("已打开 %1/%2").arg(opened).arg(total));
}

// ============================================================
// 界面事件
// ============================================================
/** 刷新设备列表：先关掉已打开的相机（否则枚举到的是被自己占用的设备），再重新枚举。 */
void MultiCameraWindow::onRefreshDevices()
{
    closeAllCameras();
    enumDevices();
    updateActionState();
    m_labelStatus->setText(QStringLiteral("设备列表已刷新"));
}

/** 打开设备表中当前选中行对应的相机。 */
void MultiCameraWindow::onOpenSelected()
{
    const int row = m_devTable->currentRow();
    if (row < 0 || row >= static_cast<int>(m_deviceRows.size())) {
        m_labelStatus->setText(QStringLiteral("请先在设备列表中选中一行"));
        return;
    }
    openCamera(m_deviceRows[row]);   // 行号要经 m_deviceRows 映射回枚举索引
}

/** 关闭设备表中当前选中行对应的相机（未打开时什么都不做）。 */
void MultiCameraWindow::onCloseSelected()
{
    const int row = m_devTable->currentRow();
    if (row < 0 || row >= static_cast<int>(m_deviceRows.size())) return;
    closeCamera(findSessionByDevice(m_deviceRows[row]));
}

/** 一键打开所有枚举到的相机；已打开的会被 openCamera 内部跳过。 */
void MultiCameraWindow::onOpenAll()
{
    for (const int devIdx : m_deviceRows)
        openCamera(devIdx);
}

/** 一键关闭所有已打开的相机。 */
void MultiCameraWindow::onCloseAll()
{
    closeAllCameras();
}

/** 下拉框切换当前相机。 */
void MultiCameraWindow::onActiveChanged(int index)
{
    if (m_updating || index < 0) return;
    const int id = m_cmbActive->itemData(index).toInt();
    selectCamera(findSessionById(id));
}

/** 双击设备行 = 快速打开（已打开则忽略）。 */
void MultiCameraWindow::onDeviceCellClicked(int row, int column)
{
    Q_UNUSED(column);
    // 双击设备行可快速打开
    if (row < 0 || row >= static_cast<int>(m_deviceRows.size())) return;
    const int devIdx = m_deviceRows[row];
    if (!findSessionByDevice(devIdx))
        openCamera(devIdx);
}

/**
 * 收到一路相机的新帧（在主线程执行）。
 * 1) 缓存最新帧（拍照/录像是取缓存，而不是直接取相机）；
 * 2) 录像中追加写文件；
 * 3) 转 QImage -> 缩放 -> 显示到对应卡片；
 * 4) 通知采集线程可以发下一帧。
 *
 * 注意：这里的 mat 是采集线程 clone 过的独立内存，可以安全引用；
 * 但仍按值传参并只在锁内保存 cs->last，避免与录像/拍照线程竞争。
 */
void MultiCameraWindow::onFrameReady(int cameraId, const cv::Mat& mat)
{
    CameraSession* cs = findSessionById(cameraId);
    if (!cs || !cs->open) return;   // 关闭后残留帧直接丢弃

    if (!mat.empty()) {
        {
            std::lock_guard<std::mutex> lock(cs->mutex);
            cs->last = mat;
        }

        // 录像：VideoWriter 只在主线程使用，因此不需要额外加锁
        if (cs->recording && cs->writer && cs->writer->isOpened())
            cs->writer->write(mat);

        if (cs->tile && cs->tile->view) {
            // cv::Mat 的 BGR888 内存布局与 QImage::Format_BGR888 一致，可直接包装（不拷贝）
            QImage qimg(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step),
                        QImage::Format_BGR888);
            QPixmap pm = QPixmap::fromImage(qimg);
            // 按卡片实际尺寸等比缩放；FastTransformation 比平滑缩放省 CPU，适合多路预览
            const QSize target = cs->tile->view->size();
            if (target.width() > 20 && target.height() > 20)
                pm = pm.scaled(target, Qt::KeepAspectRatio, Qt::FastTransformation);
            cs->tile->view->setPixmap(pm);
        }
    }

    // 无论是否显示，都要解锁，否则这一路会一直停在“忙”状态不再出图
    if (cs->grab) cs->grab->frameHandled();
}

/** 更新某一路卡片右上角的实时帧率。 */
void MultiCameraWindow::onFps(int cameraId, double fps)
{
    CameraSession* cs = findSessionById(cameraId);
    if (cs && cs->tile)
        cs->tile->fpsLabel->setText(QString::number(fps, 'f', 1) + QStringLiteral(" fps"));
}

/**
 * 单张拍摄（只针对当前相机）。
 * - 触发模式：必须触发源是 Software，才发一次软触发命令；
 * - 连续模式：相机本来就在持续出图，直接等下一帧即可（状态栏给出提示）。
 * 真正的存盘由“拍照”按钮完成，这里只负责出图/触发。
 */
void MultiCameraWindow::onSingleShot()
{
    if (!activeOpen()) return;

    const bool trigMode = (m_cmbTrigMode->currentData().toInt() == 1);
    const bool swSource = (m_cmbTrigSrc->currentData().toInt() == 7);

    if (trigMode) {
        if (!swSource) {
            m_labelStatus->setText(QStringLiteral("单张: 触发源不是 Software，请先在触发页切到软触发源"));
            return;
        }
        const int ret = runCommand("TriggerSoftware");
        if (ret != MV_OK) {
            report(ret, QStringLiteral("软件触发"));
            return;
        }
        m_labelStatus->setText(QStringLiteral("单张: 已触发，等待出图..."));
    } else {
        m_labelStatus->setText(QStringLiteral("单张: 等待下一帧..."));
    }
}

/**
 * 把某一路相机的最新缓存帧存成图片。
 * 从 cs->last 取而不是直接从相机取，保证多路之间互不干扰，
 * 也避免在存盘时阻塞采集线程。
 */
void MultiCameraWindow::saveSnap(CameraSession* cs, const QString& path)
{
    if (!cs) return;
    cv::Mat img;
    {
        // 只做一次浅拷贝，img 与 cs->last 共享数据；后续写入不受影响
        std::lock_guard<std::mutex> lock(cs->mutex);
        img = cs->last;
    }
    if (img.empty()) {
        m_labelStatus->setText(QStringLiteral("相机 %1 暂无画面，无法拍照").arg(cs->serial));
        return;
    }
    cv::imwrite(path.toStdString(), img);
}

/** 保存当前相机的一帧：弹保存对话框，文件名默认带序列号和时间戳。 */
void MultiCameraWindow::onSnap()
{
    if (!activeOpen()) return;
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("保存图片"),
        "snap_" + m_active->serial + "_" + QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss") + ".jpg",
        QStringLiteral("JPEG (*.jpg)"));
    if (path.isEmpty()) return;   // 用户取消
    saveSnap(m_active, path);
}

/**
 * 开始/停止某一路相机的录像。
 * 录制帧率优先取相机的 ResultingFrameRate（真实出图帧率），
 * 拿不到时退回 30fps，避免视频播放速度与实际不符。
 */
void MultiCameraWindow::toggleRecord(CameraSession* cs)
{
    if (!cs || !cs->open) return;

    if (!cs->recording) {
        // 用当前帧确定分辨率，没有画面则不允许开录
        cv::Mat ref;
        {
            std::lock_guard<std::mutex> lock(cs->mutex);
            ref = cs->last;
        }
        if (ref.empty()) {
            m_labelStatus->setText(QStringLiteral("相机 %1 暂无画面，无法录像").arg(cs->serial));
            return;
        }

        const QString path = QFileDialog::getSaveFileName(
            this, QStringLiteral("录制视频"),
            "rec_" + cs->serial + "_" + QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss") + ".mp4",
            QStringLiteral("MP4 (*.mp4)"));
        if (path.isEmpty()) return;

        // 查询相机的实际输出帧率，作为视频文件的 fps
        float fps = 30.0f;
        MVCC_FLOATVALUE fv = {0};
        if (MV_CC_GetFloatValue(cs->cam, "ResultingFrameRate", &fv) == MV_OK && fv.fCurValue > 1.0f)
            fps = fv.fCurValue;

        // mp4v 编码；尺寸必须与帧尺寸一致（这里用当前帧尺寸）
        cs->writer = new cv::VideoWriter(path.toStdString(),
            cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, ref.size());
        if (!cs->writer->isOpened()) {
            delete cs->writer;
            cs->writer = nullptr;
            m_labelStatus->setText(QStringLiteral("录像文件打开失败"));
            return;
        }
        cs->recording = true;
        if (cs == m_active) {
            m_btnRec->setText(QStringLiteral("停止录像"));
            m_labelStatus->setText(QStringLiteral("状态: 录像中..."));
        }
    } else {
        // 停止：release 会把 mp4 索引写完，避免文件无法播放
        if (cs->writer) {
            cs->writer->release();
            delete cs->writer;
            cs->writer = nullptr;
        }
        cs->recording = false;
        if (cs == m_active) {
            m_btnRec->setText(QStringLiteral("开始录像"));
            m_labelStatus->setText(QStringLiteral("状态: 已连接"));
        }
    }
}

/** 录像按钮：作用于当前相机。 */
void MultiCameraWindow::onRecord()
{
    toggleRecord(m_active);
}

/** 批量拍照：选一个目录，把所有已打开相机的最新帧各存一张 jpg。 */
void MultiCameraWindow::onSnapAll()
{
    if (m_cams.empty()) return;
    const QString dir = QFileDialog::getExistingDirectory(this, QStringLiteral("选择批量保存目录"));
    if (dir.isEmpty()) return;
    int ok = 0;
    for (auto& c : m_cams) {
        // 文件名带序列号，保证多路不重名
        const QString path = dir + "/snap_" + c->serial + "_" +
            QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss") + ".jpg";
        saveSnap(c.get(), path);
        if (QFile::exists(path)) ++ok;   // 以文件是否真的写出来判断成功
    }
    m_labelStatus->setText(QStringLiteral("批量拍照完成: %1/%2").arg(ok).arg(m_cams.size()));
}

/** 批量软触发：给每台已打开相机各发一次 TriggerSoftware。 */
void MultiCameraWindow::onSoftTriggerAll()
{
    int ok = 0;
    for (auto& c : m_cams) {
        if (c->open && MV_CC_SetCommandValue(c->cam, "TriggerSoftware") == MV_OK)
            ++ok;
    }
    m_labelStatus->setText(QStringLiteral("批量软触发: %1/%2").arg(ok).arg(m_cams.size()));
}

/** 把当前曝光/增益滑条的值下发给所有已打开相机（多路亮度统一）。 */
void MultiCameraWindow::onApplyExpGainAll()
{
    const int exp = m_slideExp->value();
    const int gain = m_slideGain->value();
    int ok = 0;
    for (auto& c : m_cams) {
        if (!c->open) continue;
        if (MV_CC_SetFloatValue(c->cam, "ExposureTime", static_cast<float>(exp)) == MV_OK &&
            MV_CC_SetFloatValue(c->cam, "Gain", static_cast<float>(gain)) == MV_OK)
            ++ok;
    }
    m_labelStatus->setText(QStringLiteral("已下发曝光%1us/增益%2dB 到 %3/%4")
        .arg(exp).arg(gain).arg(ok).arg(m_cams.size()));
}

/** 曝光滑条：标签实时更新，并写入当前相机（未打开时只更新标签）。 */
void MultiCameraWindow::onExp(int value)
{
    m_labelExp->setText(QString::number(value) + QStringLiteral("us"));
    if (!activeOpen() || m_updating) return;
    report(setFloatNode("ExposureTime", static_cast<float>(value)),
           QStringLiteral("曝光设置(%1us)").arg(value));
}

/** 增益滑条：同上，写入当前相机。 */
void MultiCameraWindow::onGain(int value)
{
    m_labelGain->setText(QString::number(value) + QStringLiteral("dB"));
    if (!activeOpen() || m_updating) return;
    report(setFloatNode("Gain", static_cast<float>(value)),
           QStringLiteral("增益设置(%1dB)").arg(value));
}

// ============================================================
// 结构型参数应用（需要停流）
// ============================================================
/**
 * 应用“结构型参数”（分辨率、偏移、Binning、像素格式、包大小、用户参数组等）。
 *
 * 这类参数不能在取流过程中直接修改，必须先停流，改完再重新开流。
 * 执行顺序：停录像 -> 停采集线程 -> 停流 -> 执行 fn() -> 重新开流 -> 重启采集线程。
 * 注意：如果原本正在录像，这里只是把它停掉，不会自动续录（由用户重新点录像）。
 */
void MultiCameraWindow::applyStructural(const std::function<void()>& fn)
{
    if (!activeOpen()) { fn(); return; }   // 没有打开的相机：直接执行（内部写节点会返回失败）

    CameraSession* cs = m_active;
    if (cs->recording) toggleRecord(cs);   // 先停录像，避免写完分辨率后帧尺寸不匹配

    // 先停线程再停流：反过来会让线程在已停流的句柄上取图，产生大量错误
    stopGrabThread(cs);
    MV_CC_StopGrabbing(cs->cam);

    fn();

    const int ret = MV_CC_StartGrabbing(cs->cam);
    if (ret != MV_OK) report(ret, QStringLiteral("重新开始采集"));
    startGrabThread(cs);   // 无论开流成功与否都恢复线程，保证界面还能继续显示/报错
}

// ============================================================
// 参数页刷新（读当前相机）
// ============================================================
/**
 * 读取当前相机的全部参数并回填到右侧控件。
 *
 * 两个关键点：
 * 1) m_updating 置 true：让所有写参数槽函数直接返回，防止“回填”被当成“用户修改”再写回相机；
 * 2) 每个控件用 QSignalBlocker 临时屏蔽信号，进一步避免 setValue/setCurrentIndex 触发槽函数。
 * 另外，能读到最小/最大值的节点都顺手把控件范围改成相机真实范围，避免用户设出非法值。
 */
void MultiCameraWindow::refreshUi()
{
    if (!activeOpen()) return;
    m_updating = true;
    void* cam = activeHandle();

    MVCC_INTVALUE_EX iv = {0};
    MVCC_FLOATVALUE fv = {0};
    MVCC_ENUMVALUE ev = {0};

    // ---------- 采集参数：宽/高/偏移 ----------
    if (MV_CC_GetIntValueEx(cam, "Width", &iv) == MV_OK) {
        QSignalBlocker b(m_spinWidth);
        m_spinWidth->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinWidth->setValue(static_cast<int>(iv.nCurValue));
    }
    if (MV_CC_GetIntValueEx(cam, "Height", &iv) == MV_OK) {
        QSignalBlocker b(m_spinHeight);
        m_spinHeight->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinHeight->setValue(static_cast<int>(iv.nCurValue));
    }
    if (MV_CC_GetIntValueEx(cam, "OffsetX", &iv) == MV_OK) {
        QSignalBlocker b(m_spinOffX);
        m_spinOffX->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinOffX->setValue(static_cast<int>(iv.nCurValue));
    }
    if (MV_CC_GetIntValueEx(cam, "OffsetY", &iv) == MV_OK) {
        QSignalBlocker b(m_spinOffY);
        m_spinOffY->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinOffY->setValue(static_cast<int>(iv.nCurValue));
    }

    if (MV_CC_GetEnumValue(cam, "BinningHorizontal", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbBin);
        selectComboByData(m_cmbBin, static_cast<int>(ev.nCurValue));
    }
    if (MV_CC_GetEnumValue(cam, "DecimationHorizontal", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbDec);
        selectComboByData(m_cmbDec, static_cast<int>(ev.nCurValue));
    }

    bool bv = false;
    if (MV_CC_GetBoolValue(cam, "ReverseX", &bv) == MV_OK) {
        QSignalBlocker b(m_chkRevX);
        m_chkRevX->setChecked(bv);
    }
    if (MV_CC_GetBoolValue(cam, "ReverseY", &bv) == MV_OK) {
        QSignalBlocker b(m_chkRevY);
        m_chkRevY->setChecked(bv);
    }

    // 像素格式：清空后按相机支持列表重建，最后选中当前生效的那一项
    if (MV_CC_GetEnumValue(cam, "PixelFormat", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbPixelFormat);
        m_cmbPixelFormat->clear();
        for (unsigned i = 0; i < ev.nSupportedNum; ++i) {
            const unsigned v = ev.nSupportValue[i];
            m_cmbPixelFormat->addItem(pixName(v), v);
            if (v == ev.nCurValue)
                m_cmbPixelFormat->setCurrentIndex(m_cmbPixelFormat->count() - 1);
        }
    }

    if (MV_CC_GetBoolValue(cam, "AcquisitionFrameRateEnable", &bv) == MV_OK) {
        QSignalBlocker b(m_chkRateLimit);
        m_chkRateLimit->setChecked(bv);
        m_spinRate->setEnabled(bv);
    }
    if (MV_CC_GetFloatValue(cam, "AcquisitionFrameRate", &fv) == MV_OK) {
        QSignalBlocker b(m_spinRate);
        m_spinRate->setRange(fv.fMin, fv.fMax);
        m_spinRate->setValue(fv.fCurValue);
    }

    // 曝光：滑条范围按相机能力收窄到 100us~50ms（太短太暗、太长会拖帧率），
    // 若相机范围本身异常（hi<=lo）则退回相机原始范围，避免 setRange 断言。
    if (MV_CC_GetFloatValue(cam, "ExposureTime", &fv) == MV_OK) {
        int lo = qMax(100, static_cast<int>(fv.fMin));
        int hi = qMin(50000, static_cast<int>(fv.fMax));
        const int cur = static_cast<int>(fv.fCurValue);
        if (hi <= lo) {
            lo = static_cast<int>(fv.fMin);
            hi = static_cast<int>(fv.fMax);
        }
        if (cur > hi) hi = cur;
        QSignalBlocker b(m_slideExp);
        m_slideExp->setRange(lo, hi);
        m_slideExp->setValue(qBound(lo, cur, hi));
        m_labelExp->setText(QString::number(cur) + QStringLiteral("us"));
    }
    if (MV_CC_GetFloatValue(cam, "Gain", &fv) == MV_OK) {
        QSignalBlocker b(m_slideGain);
        m_slideGain->setRange(static_cast<int>(fv.fMin), static_cast<int>(fv.fMax));
        m_slideGain->setValue(static_cast<int>(fv.fCurValue));
        m_labelGain->setText(QString::number(m_slideGain->value()) + QStringLiteral("dB"));
    }

    if (MV_CC_GetEnumValue(cam, "ExposureAuto", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbExpAuto);
        selectComboByData(m_cmbExpAuto, static_cast<int>(ev.nCurValue));
        m_slideExp->setEnabled(ev.nCurValue == 0);
    }
    if (MV_CC_GetEnumValue(cam, "GainAuto", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbGainAuto);
        selectComboByData(m_cmbGainAuto, static_cast<int>(ev.nCurValue));
        m_slideGain->setEnabled(ev.nCurValue == 0);
    }
    if (MV_CC_GetEnumValue(cam, "BalanceWhiteAuto", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbBalanceAuto);
        selectComboByData(m_cmbBalanceAuto, static_cast<int>(ev.nCurValue));
    }
    if (MV_CC_GetIntValueEx(cam, "BalanceRatio", &iv) == MV_OK) {
        QSignalBlocker b(m_spinBalance);
        m_spinBalance->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinBalance->setValue(static_cast<int>(iv.nCurValue));
    }

    if (MV_CC_GetEnumValue(cam, "TriggerMode", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbTrigMode);
        selectComboByData(m_cmbTrigMode, static_cast<int>(ev.nCurValue));
        m_btnSoftTrig->setEnabled(ev.nCurValue == 1);
    }
    // 触发源：相机只上报支持的枚举值，这里把它们翻译成可读名称（7 = Software 软触发）
    if (MV_CC_GetEnumValue(cam, "TriggerSource", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbTrigSrc);
        m_cmbTrigSrc->clear();
        for (unsigned i = 0; i < ev.nSupportedNum; ++i) {
            const unsigned v = ev.nSupportValue[i];
            QString name;
            switch (v) {
            case 0: name = QStringLiteral("Line0"); break;
            case 2: name = QStringLiteral("Line2"); break;
            case 4: name = QStringLiteral("Counter0"); break;
            case 7: name = QStringLiteral("Software"); break;
            default: name = QStringLiteral("值 %1").arg(v); break;
            }
            m_cmbTrigSrc->addItem(name, v);
            if (v == ev.nCurValue)
                m_cmbTrigSrc->setCurrentIndex(m_cmbTrigSrc->count() - 1);
        }
    }
    if (MV_CC_GetFloatValue(cam, "TriggerDelay", &fv) == MV_OK) {
        QSignalBlocker b(m_spinTrigDelay);
        m_spinTrigDelay->setRange(fv.fMin, qMin(fv.fMax, 2000000.0f));
        m_spinTrigDelay->setValue(fv.fCurValue);
    }
    if (MV_CC_GetBoolValue(cam, "TriggerCacheEnable", &bv) == MV_OK) {
        QSignalBlocker b(m_chkTrigCache);
        m_chkTrigCache->setChecked(bv);
    }

    if (MV_CC_GetBoolValue(cam, "GammaEnable", &bv) == MV_OK) {
        QSignalBlocker b(m_chkGamma);
        m_chkGamma->setChecked(bv);
        m_spinGamma->setEnabled(bv);
    }
    if (MV_CC_GetFloatValue(cam, "Gamma", &fv) == MV_OK) {
        QSignalBlocker b(m_spinGamma);
        m_spinGamma->setRange(fv.fMin, fv.fMax);
        m_spinGamma->setValue(fv.fCurValue);
    }
    if (MV_CC_GetBoolValue(cam, "BlackLevelEnable", &bv) == MV_OK) {
        QSignalBlocker b(m_chkBlack);
        m_chkBlack->setChecked(bv);
        m_spinBlack->setEnabled(bv);
    }
    if (MV_CC_GetIntValueEx(cam, "BlackLevel", &iv) == MV_OK) {
        QSignalBlocker b(m_spinBlack);
        m_spinBlack->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinBlack->setValue(static_cast<int>(iv.nCurValue));
    }

    if (MV_CC_GetIntValueEx(cam, "GevSCPSPacketSize", &iv) == MV_OK) {
        QSignalBlocker b(m_spinPacket);
        m_spinPacket->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinPacket->setValue(static_cast<int>(iv.nCurValue));
    }
    if (MV_CC_GetIntValueEx(cam, "GevSCPD", &iv) == MV_OK) {
        QSignalBlocker b(m_spinScpd);
        m_spinScpd->setRange(static_cast<int>(iv.nMin), static_cast<int>(iv.nMax));
        m_spinScpd->setValue(static_cast<int>(iv.nCurValue));
    }

    if (MV_CC_GetEnumValue(cam, "UserSetSelector", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbUserSet);
        selectComboByData(m_cmbUserSet, static_cast<int>(ev.nCurValue));
    }
    if (MV_CC_GetEnumValue(cam, "UserSetDefault", &ev) == MV_OK) {
        QSignalBlocker b(m_cmbUserSetDefault);
        selectComboByData(m_cmbUserSetDefault, static_cast<int>(ev.nCurValue));
    }

    m_updating = false;   // 回填结束，重新允许用户操作写参数
}

/**
 * 刷新设备信息区（型号/序列号/IP/温度）。
 * IP 用相机节点 GevCurrentIPAddress 重新读一次，USB 相机读不到则保留枚举时的值。
 */
void MultiCameraWindow::refreshInfo()
{
    if (!activeOpen()) return;

    MVCC_INTVALUE_EX iv = {0};
    if (MV_CC_GetIntValueEx(activeHandle(), "GevCurrentIPAddress", &iv) == MV_OK) {
        const unsigned int u = static_cast<unsigned int>(iv.nCurValue);
        m_active->ip = QString("%1.%2.%3.%4")
            .arg((u >> 24) & 0xff).arg((u >> 16) & 0xff)
            .arg((u >> 8) & 0xff).arg(u & 0xff);
    }

    QString temp = QStringLiteral("--");
    MVCC_FLOATVALUE fv = {0};
    if (MV_CC_GetFloatValue(activeHandle(), "DeviceTemperature", &fv) == MV_OK)
        temp = QString::number(fv.fCurValue, 'f', 1) + QStringLiteral(" ℃");

    m_labelInfo->setText(QStringLiteral("<b>型号：</b>%1<br><b>序列号：</b>%2<br><b>IP：</b>%3<br><b>温度：</b>%4")
        .arg(m_active->model).arg(m_active->serial).arg(m_active->ip).arg(temp));
}

// ============================================================
// 节点写入封装（作用于当前相机）
// ============================================================
// 下面几个函数把“当前相机句柄 + 节点名 + 值”封装成一行调用：
// 没有当前相机时统一返回 -1（非 MV_OK），调用方再用 report() 统一提示错误。

/** 写整型节点（如 Width/Height/Offset/包大小）。 */
int MultiCameraWindow::setIntNode(const char* node, int v)
{
    return activeHandle() ? MV_CC_SetIntValueEx(activeHandle(), node, v) : -1;
}

/** 写浮点节点（如 ExposureTime/Gain/Gamma）。 */
int MultiCameraWindow::setFloatNode(const char* node, float v)
{
    return activeHandle() ? MV_CC_SetFloatValue(activeHandle(), node, v) : -1;
}

/** 写布尔节点（如 ReverseX/GammaEnable）。 */
int MultiCameraWindow::setBoolNode(const char* node, bool v)
{
    return activeHandle() ? MV_CC_SetBoolValue(activeHandle(), node, v) : -1;
}

/** 按枚举数值写节点（如 TriggerMode/PixelFormat）。 */
int MultiCameraWindow::setEnumNode(const char* node, unsigned v)
{
    return activeHandle() ? MV_CC_SetEnumValue(activeHandle(), node, v) : -1;
}

/** 按枚举字符串写节点，可读性更好，也不依赖具体数值。 */
int MultiCameraWindow::setEnumStr(const char* node, const char* s)
{
    return activeHandle() ? MV_CC_SetEnumValueByString(activeHandle(), node, s) : -1;
}

/** 执行命令型节点（如 TriggerSoftware/UserSetSave），执行一次生效一次。 */
int MultiCameraWindow::runCommand(const char* node)
{
    return activeHandle() ? MV_CC_SetCommandValue(activeHandle(), node) : -1;
}

/** 统一的错误提示：只在失败时把错误码写到状态栏，成功则保持原提示不变。 */
void MultiCameraWindow::report(int ret, const QString& what)
{
    if (ret != MV_OK)
        m_labelStatus->setText(QStringLiteral("%1失败: 0x%2")
            .arg(what).arg(static_cast<unsigned>(ret), 0, 16));
}
