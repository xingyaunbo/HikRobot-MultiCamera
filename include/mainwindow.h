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
#include <QElapsedTimer>
#include <QFrame>
#include <QLabel>
#include <QMainWindow>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QThread>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "MvCameraControl.h"
#include <opencv2/opencv.hpp>

Q_DECLARE_METATYPE(cv::Mat)

class QGridLayout;
class QTableWidget;
class QMouseEvent;
class QTimer;

// ============================================================
// 参数快照：在后台线程一次性读完，再交给界面回填
// ============================================================
/**
 * 相机节点读一次就是一次 GigE 控制请求，正在取流时单次可达 100ms 以上。
 * 50 多个节点串行读下来要好几秒，**绝对不能放在 UI 线程**，
 * 否则界面直接假死（实测 7.7s）。所以用下面的结构在后台线程读、
 * 一次读完再整体交给界面。
 */

/** 整型节点读结果。 */
struct NodeInt   { bool ok = false; int cur = 0, min = 0, max = 0; };
/** 浮点节点读结果。 */
struct NodeFloat { bool ok = false; double cur = 0.0, min = 0.0, max = 0.0; };
/** 布尔节点读结果。 */
struct NodeBool  { bool ok = false; bool cur = false; };
/** 枚举节点读结果（含相机支持的全部取值）。 */
struct NodeEnum  { bool ok = false; int cur = 0; std::vector<unsigned> supported; };

/** 一路相机参数的一次性快照。 */
struct CamParams
{
    NodeInt width, height, offsetX, offsetY;
    NodeInt balanceRatio, blackLevel, packetSize, packetDelay, ipAddress;
    NodeFloat exposure, gain, frameRate, triggerDelay, gamma, temperature;
    NodeBool reverseX, reverseY, frameRateEnable, triggerCache, gammaEnable, blackLevelEnable;
    NodeEnum binning, decimation, pixelFormat, exposureAuto, gainAuto, balanceAuto,
             triggerMode, triggerSource, userSet, userSetDefault;
};

Q_DECLARE_METATYPE(CamParams)

/**
 * 参数读取线程：每次刷新创建一个，读完就退出。
 * 只做 SDK 节点读取，不碰任何 QWidget；结果通过信号回到 UI 线程。
 */
class ParamReader : public QThread
{
    Q_OBJECT

public:
    /**
     * @param cam   相机句柄（调用方需保证读取期间句柄有效，关闭相机前会 wait）
     * @param token 请求序号，用于丢弃过期的读取结果
     */
    ParamReader(void* cam, int token, QObject* parent = nullptr);

signals:
    /** 读取完成，params 为全部节点快照。 */
    void done(int token, const CamParams& params);

protected:
    void run() override;

private:
    void* m_cam;
    int m_token;
};

/**
 * 参数写入线程：把节点写操作从 UI 线程移走。
 *
 * 取流时一次 `MV_CC_SetFloatValue` 要 300~800ms（GigE 控制通道被图像流量挤占），
 * 直接放在 UI 线程会导致拖一下曝光滑条就卡半秒。这里改成异步队列：
 *   - UI 线程只负责入队，立即返回；
 *   - 同一个节点在队列里只保留最新值（拖滑条不会堆积几十个写请求）；
 *   - 关闭相机前会先丢弃队列并等待当前写完成，避免用到已销毁的句柄。
 */
class ParamWriter : public QThread
{
    Q_OBJECT

public:
    explicit ParamWriter(QObject* parent = nullptr);
    ~ParamWriter() override;

    void floatValue(void* cam, const char* node, float v);        //!< 写浮点节点
    void intValue(void* cam, const char* node, int v);            //!< 写整型节点
    void boolValue(void* cam, const char* node, bool v);          //!< 写布尔节点
    void enumValue(void* cam, const char* node, unsigned v);      //!< 按枚举值写
    void enumString(void* cam, const char* node, const char* s);  //!< 按枚举字符串写
    void command(void* cam, const char* node);                    //!< 执行命令型节点

    /** 丢弃队列中所有待写任务（关闭相机前调用）。 */
    void clearPending();

    /** 等待当前正在执行的那一次写完成。 */
    void waitIdle();

    /** 停止线程并等待退出（析构/退出程序时调用）。 */
    void shutdown();

signals:
    /** 某次写入失败，node 为节点名，code 为 SDK 错误码。 */
    void writeFailed(const QString& node, int code);

protected:
    void run() override;

private:
    enum Kind { KFloat, KInt, KBool, KEnum, KEnumStr, KCommand };

    struct Job
    {
        Kind kind = KFloat;
        void* cam = nullptr;
        std::string node;
        double num = 0.0;
        std::string text;
    };

    void push(Job job);

    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::deque<Job> m_jobs;
    std::atomic<bool> m_running{true};
    bool m_busy = false;
};

// ============================================================
// 单路采集线程（每台相机一个）
// ============================================================
/**
 * 一路相机的采集线程。
 *
 * 核心设计：**只做必要的像素转换**。
 * 相机原始帧可能是 Bayer/Mono，转成 BGR8 是整个链路里最耗 CPU 的一步，
 * 因此这里按需求决定“这一帧要不要转”：
 *   - 预览：默认限流到 25fps，并先缩小到卡片尺寸再发给界面（界面只处理小图）；
 *   - 拍照：界面调用 requestFullFrame()，只转换并回传一帧整帧；
 *   - 录像：界面 setWantFull(true)，期间每帧都回传整帧。
 * 不需要的帧直接归还 SDK 缓冲，不做任何拷贝和转换。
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

    /** 界面处理完一帧预览后调用，解除“忙”标志，避免事件队列积压。 */
    void previewHandled();

    /** 设置预览目标尺寸（卡片尺寸变化时由界面调用），采集线程据此先缩小再送显。 */
    void setPreviewSize(const QSize& size);

    /** 请求下一整帧（拍照用）：只转换一帧整帧，通过 fullFrameReady 回传。 */
    void requestFullFrame();

    /** 录像期间持续索取整帧；关闭录像后恢复只送预览，避免整帧拷贝的额外开销。 */
    void setWantFull(bool on);

    /**
     * 开启“采集线程自己触发”模式。
     *
     * 相机被设为软触发后不会自己出图，必须有人发 TriggerSoftware。
     * 由本线程按 intervalMs 自己触发，好处是：
     *   - 预览不再占用 UI 线程去做控制通道写操作（GigE 控制通道在取流时很慢）；
     *   - 拍照时四路各自在本线程触发，几乎同一时刻曝光，不需要 UI 串行等待。
     */
    void setSelfTrigger(bool on, int intervalMs = 300);

    /**
     * 暂停/恢复“预览自动触发”。
     *
     * 拍照期间把其他相机的预览停掉，让链路上只剩要拍的那几帧，
     * 把带宽全留给照片，这是“照片不缺包”的关键保证。
     */
    void setPreviewPaused(bool on);

    /**
     * 设置拍照触发的绝对时刻（steady 时钟毫秒）。
     *
     * 批量拍照时主线程给四路设同一个时刻，四个采集线程都睡到那一刻再触发，
     * 这样四张照片的曝光时刻差只在毫秒级，而不是各自醒来就触发（可能差几十毫秒）。
     * 传 0 表示不等待，立即触发（单张拍照用）。
     */
    void setShotDeadline(qint64 steadyMs);

signals:
    /** 缩小后的预览图（尺寸不超过 setPreviewSize 指定的值）。 */
    void previewReady(int cameraId, const cv::Mat& mat);

    /**
     * 整帧原图，仅在有拍照/录像需求时发出。
     * @param lostPackets 本帧丢包数（0 表示完整帧）；不为 0 时图像会撕裂/错位，不能直接当照片用。
     */
    void fullFrameReady(int cameraId, const cv::Mat& mat, int lostPackets);

    /** 每秒上报一次相机实际收到的帧率。 */
    void fpsChanged(int cameraId, double fps);

protected:
    /** 线程主循环：取图 -> 按需转换/缩小 -> 发信号 -> 统计帧率。 */
    void run() override;

private:
    /** 反复丢帧直到连续一次超时，说明队列和在途帧都已清空（拍照前用）。 */
    void drainUntilQuiet(int maxMs);

    /** 拍照期间打开/关闭本机链路限速：打开后这一帧独占带宽，不会缺包。 */
    void applyShotLinkLimit(bool on);

    int m_id;                      //!< 会话 id，随信号一起发出
    void* m_cam;                   //!< 相机句柄（MV_CC_* 使用的 void*）
    std::atomic<bool> m_running{true};      //!< 采集循环开关，stop() 置 false
    std::atomic<bool> m_previewBusy{false}; //!< 上一帧预览界面还没画完，跳过送显
    std::atomic<bool> m_wantFull{false};    //!< 录像中：每帧都要整帧
    std::atomic<bool> m_fullOnce{false};    //!< 拍照：只要下一整帧
    std::atomic<bool> m_selfTrigger{false}; //!< 软触发模式下由本线程自己发 TriggerSoftware
    std::atomic<int> m_triggerMs{300};      //!< 预览触发间隔(ms)，即预览帧率 = 1000/该值
    std::atomic<bool> m_previewPaused{false}; //!< 拍照期间暂停预览触发，带宽全部让给照片
    std::atomic<qint64> m_shotDeadlineMs{0};  //!< 本次拍照的触发时刻（steady 毫秒，0=立即触发）
    int m_shotLimitBps = 200000000;  //!< 拍照时使用的链路限速值（bps）
    int m_shotTimeoutMs = 1000;      //!< 拍照等帧超时（按帧大小自适应，像素越高等越久）
    bool m_limitProbed = false;      //!< 是否已探测过相机是否支持链路限速节点
    bool m_limitSupported = false;   //!< 相机是否支持 DeviceLinkThroughputLimit
    std::atomic<int> m_previewW{1280};      //!< 预览目标宽（卡片尺寸）
    std::atomic<int> m_previewH{960};       //!< 预览目标高
    std::vector<unsigned char> m_buf;       //!< 像素转换输出缓冲，按帧复用避免反复分配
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

    /** 卡片尺寸变化，通知采集线程调整预览缩放尺寸。 */
    void previewSizeChanged(int cameraId, const QSize& size);

protected:
    /** 左键点击 -> 发出 clicked。 */
    void mousePressEvent(QMouseEvent* event) override;

    /** 布局变化 -> 上报图像区尺寸，采集线程据此缩小预览图。 */
    void resizeEvent(QResizeEvent* event) override;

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
    double lastFps = 0.0;   //!< 最近一次上报的相机帧率（录制时用作视频 fps，避免再读节点）

    cv::Mat last;           //!< 最近一次整帧（拍照/录像用，仅按需更新）
    std::mutex mutex;       //!< 保护 last（采集回调与拍照可能并发）

    CameraTile* tile = nullptr;  //!< 本路画面卡片

    cv::VideoWriter* writer = nullptr;  //!< 录像器，未录像时为 nullptr
    bool recording = false;             //!< 是否正在录像
    QString pendingRecordPath;          //!< 待创建录像文件的路径（等第一整帧到了才知道分辨率）
    QString pendingSnapPath;            //!< 待保存的拍照路径（等下一整帧到了再落盘）
    int snapRetry = 0;                  //!< 本张照片因缺包已重拍次数（最多 3 次）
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
    void onPreview(int cameraId, const cv::Mat& mat);          //!< 显示一路的缩小预览图
    void onFullFrame(int cameraId, const cv::Mat& mat, int lostPackets); //!< 处理一路的整帧（拍照/录像），含丢包数
    void onPreviewSizeChanged(int cameraId, const QSize& size); //!< 卡片尺寸变化 -> 调整缩放
    void onFps(int cameraId, double fps);

    // ---------- 拍照 / 录像 / 批量动作 ----------
    void onSingleShot();
    void onSnap();
    void onRecord();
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
    void startParamRefresh();                    //!< 启动后台线程读取当前相机全部参数
    void applyParams(const CamParams& params);   //!< 把参数快照回填到控件
    void onParamsReady(int token, const CamParams& params);  //!< 后台读取完成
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
    void saveSnap(CameraSession* cs, const QString& path, qint64 deadlineMs = 0); //!< 保存一路最新帧
    void finishSnapOne(CameraSession* cs, bool ok, const QString& path); //!< 一张拍照结束（成败都走这里收尾）
    void requestSnapAll();       //!< 「全部拍照」入口：选目录 + 入队
    void startSnapAllBatch();    //!< 真正开始一批（从队列取一组）
    void chooseSnapDir();        //!< 选择批量保存目录（记住上次选择）
    void updateSnapDirLabel();   //!< 刷新保存目录显示
    void toggleRecord(CameraSession* cs);                  //!< 开/停一路录像

private:
    // ---------- 设备与相机会话 ----------
    MV_CC_DEVICE_INFO_LIST m_devList = {0};  //!< SDK 枚举结果（原始设备信息）
    std::vector<int> m_deviceRows;   // 列表行 -> 枚举索引（已按序列号去重）
    std::vector<std::unique_ptr<CameraSession>> m_cams;  //!< 已打开相机（动态数量，无上限）
    CameraSession* m_active = nullptr;  //!< 当前相机（参数页作用对象）
    int m_nextId = 1;                   //!< 会话 id 分配器
    bool m_updating = false;            //!< true 表示正在回填参数，忽略控件信号
    bool m_batchOpening = false;        //!< true 表示正在批量打开，暂不逐台切换当前相机
    int m_snapAllPending = 0;           //!< 批量拍照：还没落盘的相机数
    int m_snapAllDone = 0;              //!< 批量拍照：已成功落盘的相机数
    int m_snapAllFailed = 0;            //!< 批量拍照：缺包放弃/超时的相机数
    int m_snapAllTotal = 0;             //!< 批量拍照：本次请求的相机总数
    QTimer* m_snapTimeout = nullptr;    //!< 拍照超时兜底：恢复预览、结束批量状态
    QString m_snapDir;                  //!< 批量拍照保存目录（记住，不用每次选）
    int m_snapQueue = 0;                //!< 连点「全部拍照」排队的组数
    bool m_snapBatchActive = false;     //!< 是否有某一组正在拍
    QPushButton* m_btnSnapDir = nullptr; //!< 选择保存目录
    QLabel* m_labelSnapDir = nullptr;   //!< 当前保存目录（显示 + 悬停看全路径）
    ParamReader* m_reader = nullptr;    //!< 正在运行的参数读取线程（同一时间只允许一个）
    int m_paramToken = 0;               //!< 参数读取请求序号，用于丢弃过期结果
    bool m_refreshAgain = false;        //!< 读取进行中又收到刷新请求，结束后补一次
    ParamWriter* m_writer = nullptr;    //!< 参数异步写入线程
    bool m_syncWrite = false;           //!< true 时节点写入改为同步（applyStructural 内部使用）
    QTimer* m_expDebounce = nullptr;    //!< 曝光滑条防抖
    QTimer* m_gainDebounce = nullptr;   //!< 增益滑条防抖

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
