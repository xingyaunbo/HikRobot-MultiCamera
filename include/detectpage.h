#ifndef DETECTPAGE_H
#define DETECTPAGE_H

#include <QFutureWatcher>
#include <QLabel>
#include <QPoint>
#include <QRect>
#include <QTimer>
#include <QWidget>

#include <opencv2/opencv.hpp>

#include "defectdetector.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QRubberBand;
class QSpinBox;

/**
 * 等比例缩放的图像显示控件，支持手动框选 ROI。
 */
class ImageView : public QLabel
{
    Q_OBJECT

public:
    explicit ImageView(const QString& title, QWidget* parent = nullptr);

    void setImage(const cv::Mat& mat);
    void clearImage();
    void setRoiSelectionEnabled(bool enabled);

signals:
    void roiSelected(const QRect& roi);   //!< 图像坐标

protected:
    void resizeEvent(QResizeEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;

    /** 固定建议尺寸：避免 QLabel 按 pixmap 计算 sizeHint，导致布局反复触发 resize 形成自激。 */
    QSize sizeHint() const override;

private:
    void updatePixmap();
    QRect toImageRect(const QRect& widgetRect) const;

    QImage m_image;
    QPixmap m_pixmap;
    QRect m_displayRect;
    QString m_title;
    QSize m_lastRenderSize;   //!< 上次绘制时的控件尺寸，尺寸没变就不重复缩放

    bool m_roiEnabled = false;
    QRubberBand* m_band = nullptr;
    QPoint m_dragStart;
};

/**
 * 一次检测的完整产物（后台线程算好再回传，界面只做显示）。
 */
struct DetectOutcome
{
    defect::Result result;
    cv::Mat roiView;    //!< 原图 + 产品分割轮廓
    cv::Mat dispView;   //!< 当前选择的结果视图
    QString error;      //!< 非空表示后台算法抛异常（避免异常穿出 QFuture::result 导致崩溃）
};

/**
 * 算法检测页（合并自“照片算法处理测试”项目，并按现场流程扩展）。
 *
 * 处理管线：
 *   平场校正 -> 去高光 -> 保边去噪 -> CLAHE -> 产品分割(ROI)
 *   -> 缺陷增强(黑帽/DOG/局部均值/Gabor/Sobel) -> 阈值分割(全局稳健/局部μ+kσ/自适应)
 *   -> 面积/长宽比/圆度/对比度筛选 -> 形态分类 -> 标注显示
 *
 * 所有阈值都在界面上可调，不做硬编码；算法在 QtConcurrent 后台线程执行，界面不卡。
 */
class DetectPage : public QWidget
{
    Q_OBJECT

public:
    explicit DetectPage(QWidget* parent = nullptr);
    ~DetectPage() override;

    void openImage(const QString& path);
    void setImage(const cv::Mat& bgr, const QString& name = QString());
    bool hasImage() const { return !m_image.empty(); }

protected:
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;

private slots:
    void onOpen();
    void onSave();
    void onReset();
    void onRoiSelected(const QRect& roi);
    void process();
    void onDetectFinished();

private:
    void buildUi();
    void updateEnabledState();   //!< 根据勾选/下拉项启用或置灰相关参数
    defect::Params params() const;
    void updateResultView();
    void startJob();
    void applyOutcome(const DetectOutcome& outcome);

    cv::Mat m_image;
    defect::Result m_result;
    cv::Mat m_display;
    QString m_path;
    cv::Rect m_manualRoi;

    QFutureWatcher<DetectOutcome>* m_watcher = nullptr;
    quint64 m_requestId = 0;
    quint64 m_runningId = 0;

    ImageView* m_viewOrig = nullptr;
    ImageView* m_viewResult = nullptr;

    // ---------- 预处理 ----------
    QCheckBox* m_chkFlat = nullptr;
    QDoubleSpinBox* m_spinFfDiv = nullptr;
    QDoubleSpinBox* m_spinFfTarget = nullptr;

    QCheckBox* m_chkHighlight = nullptr;
    QSpinBox* m_spinHlThresh = nullptr;
    QSpinBox* m_spinHlDilate = nullptr;
    QDoubleSpinBox* m_spinInpaintR = nullptr;

    QComboBox* m_cmbDenoise = nullptr;
    QSpinBox* m_spinDenoiseK = nullptr;

    QCheckBox* m_chkClahe = nullptr;
    QDoubleSpinBox* m_spinClaheClip = nullptr;
    QSpinBox* m_spinClaheTile = nullptr;

    // ---------- 产品分割 (ROI) ----------
    QComboBox* m_cmbRoi = nullptr;
    QComboBox* m_cmbPolarity = nullptr;
    QDoubleSpinBox* m_spinSegOffset = nullptr;
    QSpinBox* m_spinRoiAdBlock = nullptr;
    QDoubleSpinBox* m_spinRoiAdC = nullptr;
    QLabel* m_labelRoiHint = nullptr;

    // ---------- 缺陷增强 ----------
    QComboBox* m_cmbBg = nullptr;
    QSpinBox* m_spinBgSize = nullptr;
    QDoubleSpinBox* m_spinGaborLambda = nullptr;
    QSpinBox* m_spinGaborKernel = nullptr;
    QSpinBox* m_spinGaborStep = nullptr;

    // ---------- 阈值分割 ----------
    QComboBox* m_cmbSeg = nullptr;
    QDoubleSpinBox* m_spinK = nullptr;
    QSpinBox* m_spinLocalWin = nullptr;
    QDoubleSpinBox* m_spinLocalK = nullptr;
    QSpinBox* m_spinSegAdBlock = nullptr;
    QDoubleSpinBox* m_spinSegAdC = nullptr;
    QDoubleSpinBox* m_spinContrast = nullptr;

    // ---------- 后处理与判定 ----------
    QSpinBox* m_spinMinArea = nullptr;
    QSpinBox* m_spinMaxArea = nullptr;
    QDoubleSpinBox* m_spinMinAspect = nullptr;
    QDoubleSpinBox* m_spinMaxAspect = nullptr;
    QDoubleSpinBox* m_spinMinCirc = nullptr;
    QDoubleSpinBox* m_spinScratchAspect = nullptr;
    QDoubleSpinBox* m_spinSpotCirc = nullptr;

    QComboBox* m_cmbView = nullptr;

    QLabel* m_labelFile = nullptr;
    QLabel* m_labelStats = nullptr;
    QLabel* m_labelStatus = nullptr;

    QTimer m_debounce;
};

#endif  // DETECTPAGE_H
