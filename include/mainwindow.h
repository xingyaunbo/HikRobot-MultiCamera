/**
 * @file mainwindow.h
 * @brief 海康 MVS 多相机采集界面。
 *
 * 分三层：
 *   GrabThread        —— 每台相机一个采集线程，负责取流并统一转成 BGR8；
 *   CameraTile        —— 一路相机的画面卡片（标题 + 实时帧率 + 图像）；
 *   MultiCameraWindow —— 主窗口：设备枚举、打开/关闭、预览网格、参数页、拍照录像。
 *
 * 线程模型：SDK 取流全部在各路 GrabThread 中完成，画面通过信号回到 UI 线程；
 * 相机句柄、参数写入、存图和录像都只在 UI 线程操作，避免并发访问 SDK。
 */
#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFrame>
#include <QLabel>
#include <QMainWindow>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QThread>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "MvCameraControl.h"
#include <opencv2/opencv.hpp>

Q_DECLARE_METATYPE(cv::Mat)

class QGridLayout;
class QTableWidget;
class QMouseEvent;

// ============================================================
// 单路采集线程（每台相机一个）
// ============================================================
/**
 * 一路相机的采集线程。
 *
 * 每台相机独立一个线程：取图、像素格式转换、丢帧控制都在本线程完成，
 * 只把转换好的 cv::Mat 通过信号交给 UI 线程显示。多路相机因此互不阻塞。
 */
class GrabThread : public QThread
{
    Q_OBJECT

public:
    /**
     * @param cameraId 会话 id，用于让界面知道这一帧属于哪台相机
     * @param cam      相机句柄（生命周期由主线程的 CameraSession 管理，本线程不销毁）
     */
    GrabThread(int cameraId, void* cam, QObject* parent = nullptr);

    /** 请求停止采集：置标志位，run() 会在下一次循环判断时退出。 */
    void stop();

    /** UI 线程处理完一帧后调用，解除“忙”标志，允许发送下一帧（用于丢帧控制）。 */
    void frameHandled();

signals:
    /** 一帧已转成 BGR8 的图像，跨线程发到 UI 线程显示/录像。 */
    void frameReady(int cameraId, const cv::Mat& mat);

    /** 每秒上报一次实际送显帧率。 */
    void fpsChanged(int cameraId, double fps);

protected:
    /** 线程主循环：取图 -> 转 BGR8 -> 发信号 -> 统计帧率。 */
    void run() override;

private:
    int m_id;                      //!< 会话 id，随信号一起发出
    void* m_cam;                   //!< 相机句柄（MV_CC_* 使用的 void*）
    std::atomic<bool> m_running{true};   //!< 采集循环开关，stop() 置 false
    std::atomic<bool> m_frameBusy{false};//!< UI 是否还在画上一帧，true 表示要丢帧
    std::vector<unsigned char> m_buf;    //!< 像素转换输出缓冲，按帧复用避免反复分配
};

// ============================================================
// 一路相机的画面 + 标题栏，点击可切换为“当前相机”
// ============================================================
/**
 * 一路相机的预览卡片。
 * 点击卡片任意位置发出 clicked(id)，主窗口据此把它设为当前相机（参数页随之切换）。
 */
class CameraTile : public QFrame
{
    Q_OBJECT

public:
    /**
     * @param cameraId 会话 id（信号里回传，用于定位是哪一路）
     * @param title    卡片标题，通常是“型号 + 序列号”
     */
    CameraTile(int cameraId, const QString& title, QWidget* parent = nullptr);

    /** 高亮/取消高亮（橙色边框表示当前相机）。 */
    void setActive(bool active);

    /** 更新标题文字。 */
    void setTitle(const QString& title);

    QLabel* view = nullptr;      //!< 图像显示区
    QLabel* fpsLabel = nullptr;  //!< 右上角实时帧率

signals:
    /** 卡片被左键点击，参数为会话 id。 */
    void clicked(int cameraId);

protected:
    /** 左键点击 -> 发出 clicked。 */
    void mousePressEvent(QMouseEvent* event) override;

private:
    int m_id;                       //!< 会话 id
    QLabel* m_titleLabel = nullptr; //!< 标题标签
};

// ============================================================
// 一路已打开相机的运行时状态
// ============================================================
/**
 * 一路已打开相机的运行时状态。
 * 这是多相机管理的最小单元：句柄、采集线程、画面卡片、录像器都挂在这里，
 * 关闭相机时整块销毁，避免资源遗漏。
 */
struct CameraSession
{
    int id = -1;            //!< 会话 id（自增），信号里用它区分是哪一路
    int deviceIndex = -1;   //!< 设备枚举索引，用于判断“该设备是否已打开”
    void* cam = nullptr;    //!< 相机句柄（MV_CC_* 的 void* 句柄）
    GrabThread* grab = nullptr;  //!< 本路采集线程
    bool open = false;      //!< 是否已成功打开并正在采集

    QString model;          //!< 型号
    QString serial;         //!< 序列号
    QString ip;             //!< IP（USB 相机显示 "USB"）

    cv::Mat last;           //!< 最新一帧，拍照/录像从这里取
    std::mutex mutex;       //!< 保护 last（采集回调与拍照可能并发）

    CameraTile* tile = nullptr;  //!< 本路画面卡片

    cv::VideoWriter* writer = nullptr;  //!< 录像器，未录像时为 nullptr
    bool recording = false;             //!< 是否正在录像
};

// ============================================================
// 主窗口
// ============================================================
/**
 * 主窗口：多相机采集与控制。
 *
 * 功能概览：
 *   - 枚举/刷新设备，按序列号去重；
 *   - 单台打开/关闭、全部打开/关闭，每路一张预览卡片自动排布成网格；
 *   - 切换“当前相机”，右侧参数页只作用于当前相机；
 *   - 拍照、录像、批量拍照、批量软触发、批量下发曝光增益。
 *
 * 相机数量没有硬编码上限：m_cams 是动态列表，预览网格按路数自动重排。
 */
class MultiCameraWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MultiCameraWindow(QWidget* parent = nullptr);
    ~MultiCameraWindow() override;

private slots:
    // ---------- 设备与打开/关闭 ----------
    void onRefreshDevices();
    void onOpenSelected();
    void onCloseSelected();
    void onOpenAll();
    void onCloseAll();

    // ---------- 当前相机切换 ----------
    void onActiveChanged(int index);
    void onDeviceCellClicked(int row, int column);

    // ---------- 帧显示 / 帧率 ----------
    void onFrameReady(int cameraId, const cv::Mat& mat);
    void onFps(int cameraId, double fps);

    // ---------- 拍照 / 录像 / 批量动作 ----------
    void onSingleShot();
    void onSnap();
    void onRecord();
    void onSnapAll();
    void onSoftTriggerAll();
    void onApplyExpGainAll();

    // ---------- 曝光 / 增益滑条 ----------
    void onExp(int value);
    void onGain(int value);

private:
    // ---------- 界面搭建 ----------
    void buildUi();            //!< 创建主界面骨架并连接按钮信号
    void buildTabs();          //!< 创建右侧参数页，并连接所有参数控件信号
    void updateActionState();  //!< 按“已打开/总数”刷新按钮可用状态与计数

    // ---------- 设备 / 相机管理 ----------
    void enumDevices();               //!< 枚举设备并按序列号去重
    void openCamera(int deviceIndex); //!< 打开一台相机（建句柄、卡片、采集线程）
    void closeCamera(CameraSession* cs);   //!< 关闭一路并释放资源
    void closeAllCameras();                //!< 关闭全部
    void selectCamera(CameraSession* cs);  //!< 切换当前相机
    void refreshDeviceTable();             //!< 刷新设备表格
    void refreshActiveCombo();             //!< 重建当前相机下拉框
    void reflowTiles();                    //!< 按路数重排预览网格

    CameraSession* findSessionById(int id);                     //!< 按会话 id 查
    CameraSession* findSessionByDevice(int deviceIndex) const;  //!< 按设备索引查
    void* activeHandle() const;   //!< 当前相机句柄，未选中返回 nullptr
    bool activeOpen() const;      //!< 当前相机是否已打开可用

    void startGrabThread(CameraSession* cs);  //!< 启动一路采集线程
    void stopGrabThread(CameraSession* cs);   //!< 停止并回收一路采集线程

    // ---------- 参数读写（作用于当前相机）----------
    void applyStructural(const std::function<void()>& fn); //!< 停流 -> 改参数 -> 重开流
    void refreshUi();        //!< 读回当前相机参数并回填控件
    void refreshInfo();      //!< 刷新设备信息（IP/温度等）
    int setIntNode(const char* node, int v);       //!< 写整型节点
    int setFloatNode(const char* node, float v);   //!< 写浮点节点
    int setBoolNode(const char* node, bool v);     //!< 写布尔节点
    int setEnumNode(const char* node, unsigned v); //!< 按枚举值写节点
    int setEnumStr(const char* node, const char* s); //!< 按枚举字符串写节点
    int runCommand(const char* node);              //!< 执行命令型节点
    void report(int ret, const QString& what);     //!< 失败时统一写状态栏

    // ---------- 设备信息 ----------
    QString deviceModel(int index) const;   //!< 型号
    QString deviceSerial(int index) const;  //!< 序列号
    QString deviceIp(int index) const;      //!< IP（USB 返回 "USB"）

    // ---------- 动作 ----------
    void saveSnap(CameraSession* cs, const QString& path); //!< 保存一路最新帧
    void toggleRecord(CameraSession* cs);                  //!< 开/停一路录像

private:
    // ---------- 设备与相机会话 ----------
    MV_CC_DEVICE_INFO_LIST m_devList = {0};  //!< SDK 枚举结果（原始设备信息）
    std::vector<int> m_deviceRows;   // 列表行 -> 枚举索引（已按序列号去重）
    std::vector<std::unique_ptr<CameraSession>> m_cams;  //!< 已打开相机（动态数量，无上限）
    CameraSession* m_active = nullptr;  //!< 当前相机（参数页作用对象）
    int m_nextId = 1;                   //!< 会话 id 分配器
    bool m_updating = false;            //!< true 表示正在回填参数，忽略控件信号

    // ---------- 预览网格 ----------
    QWidget* m_previewHost = nullptr;   //!< 预览区容器
    QGridLayout* m_grid = nullptr;      //!< 放置各路 CameraTile 的网格

    // ---------- 批量控制按钮 ----------
    QPushButton* m_btnOpenAll = nullptr;   //!< 全部打开
    QPushButton* m_btnCloseAll = nullptr;  //!< 全部关闭
    QPushButton* m_btnSnapAll = nullptr;   //!< 全部拍照
    QPushButton* m_btnTrigAll = nullptr;   //!< 全部软触发
    QPushButton* m_btnApplyAll = nullptr;  //!< 曝光/增益下发到全部

    // ---------- 曝光/增益滑条（作用于当前相机）----------
    QSlider* m_slideExp = nullptr;
    QLabel* m_labelExp = nullptr;
    QSlider* m_slideGain = nullptr;
    QLabel* m_labelGain = nullptr;

    // ---------- 设备表 ----------
    QTableWidget* m_devTable = nullptr;   //!< 型号 / 序列号 / IP

    // ---------- 当前相机相关 ----------
    QComboBox* m_cmbActive = nullptr;  //!< 当前相机下拉框
    QLabel* m_labelCam = nullptr;      //!< 当前相机详细信息
    QPushButton* m_btnShot = nullptr;  //!< 单张拍摄
    QPushButton* m_btnSnap = nullptr;  //!< 拍照（存盘）
    QPushButton* m_btnRec = nullptr;   //!< 开始/停止录像

    // ---------- 状态与参数页 ----------
    QLabel* m_labelStatus = nullptr, *m_labelCount = nullptr;
    QTabWidget* m_tabs = nullptr;

    // ===== 参数页控件（全部作用于当前相机）=====

    // 采集页：分辨率 / 偏移 / Binning / 抽像 / 镜像 / 像素格式 / 帧率
    QSpinBox* m_spinWidth = nullptr;
    QSpinBox* m_spinHeight = nullptr;
    QSpinBox* m_spinOffX = nullptr;
    QSpinBox* m_spinOffY = nullptr;
    QComboBox* m_cmbBin = nullptr;
    QComboBox* m_cmbDec = nullptr;
    QCheckBox* m_chkRevX = nullptr;
    QCheckBox* m_chkRevY = nullptr;
    QComboBox* m_cmbPixelFormat = nullptr;
    QCheckBox* m_chkRateLimit = nullptr;
    QDoubleSpinBox* m_spinRate = nullptr;

    // 曝光/增益页：自动模式 + 手动值 + 白平衡
    QComboBox* m_cmbExpAuto = nullptr;
    QComboBox* m_cmbGainAuto = nullptr;
    QComboBox* m_cmbBalanceAuto = nullptr;
    QComboBox* m_cmbBalanceSel = nullptr;
    QSpinBox* m_spinBalance = nullptr;

    // 触发页：模式 / 源 / 延时 / 缓存 / 软触发
    QComboBox* m_cmbTrigMode = nullptr;
    QComboBox* m_cmbTrigSrc = nullptr;
    QDoubleSpinBox* m_spinTrigDelay = nullptr;
    QCheckBox* m_chkTrigCache = nullptr;
    QPushButton* m_btnSoftTrig = nullptr;

    // 图像处理页：Gamma / 黑电平
    QCheckBox* m_chkGamma = nullptr;
    QDoubleSpinBox* m_spinGamma = nullptr;
    QCheckBox* m_chkBlack = nullptr;
    QSpinBox* m_spinBlack = nullptr;

    // 传输/设备页：包大小 / 包间隔 / 设备信息 / 用户参数组
    QSpinBox* m_spinPacket = nullptr;
    QSpinBox* m_spinScpd = nullptr;
    QLabel* m_labelInfo = nullptr;
    QComboBox* m_cmbUserSet = nullptr;
    QComboBox* m_cmbUserSetDefault = nullptr;
};

#endif  // MAINWINDOW_H
