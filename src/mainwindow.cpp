#include "mainwindow.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QDateTime>
#include <QDebug>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontMetrics>
#include <QFormLayout>
#include <QGridLayout>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QSet>
#include <QSettings>
#include <QSignalBlocker>
#include <QStatusBar>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cstring>

/**
 * 预览限流间隔（毫秒）：25fps。
 * 多路同时预览时人眼 25fps 已经够用，而把送显频率降下来能显著减少
 * UI 线程的绘制压力和采集线程的缩放次数。
 */
static constexpr qint64 kPreviewIntervalMs = 40;

/**
 * 拍照因缺包允许的最大重拍次数。
 * 缺包的帧会出现横条/错位/灰块，直接存就是废片；宁可重拍也不能存坏图。
 */
static constexpr int kSnapMaxRetry = 5;

/** 进程内共享的单调时钟（毫秒），用于让四路相机在同一时刻触发。 */
static qint64 steadyNowMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// ============================================================
// 参数写入线程
// ============================================================
ParamWriter::ParamWriter(QObject* parent) : QThread(parent)
{
}

ParamWriter::~ParamWriter()
{
    shutdown();
}

void ParamWriter::floatValue(void* cam, const char* node, float v)
{
    Job j; j.kind = KFloat; j.cam = cam; j.node = node; j.num = v;
    push(std::move(j));
}

void ParamWriter::intValue(void* cam, const char* node, int v)
{
    Job j; j.kind = KInt; j.cam = cam; j.node = node; j.num = v;
    push(std::move(j));
}

void ParamWriter::boolValue(void* cam, const char* node, bool v)
{
    Job j; j.kind = KBool; j.cam = cam; j.node = node; j.num = v ? 1.0 : 0.0;
    push(std::move(j));
}

void ParamWriter::enumValue(void* cam, const char* node, unsigned v)
{
    Job j; j.kind = KEnum; j.cam = cam; j.node = node; j.num = v;
    push(std::move(j));
}

void ParamWriter::enumString(void* cam, const char* node, const char* s)
{
    Job j; j.kind = KEnumStr; j.cam = cam; j.node = node; j.text = s;
    push(std::move(j));
}

void ParamWriter::command(void* cam, const char* node)
{
    Job j; j.kind = KCommand; j.cam = cam; j.node = node;
    push(std::move(j));
}

/**
 * 入队。
 * 同一相机同一节点的未执行任务只保留最新值：拖曝光滑条时队列里永远只有一条待写，
 * 不会因为写入慢而堆积几十个过期值。
 */
void ParamWriter::push(Job job)
{
    {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (!m_running) return;
        for (auto it = m_jobs.rbegin(); it != m_jobs.rend(); ++it) {
            if (it->cam == job.cam && it->node == job.node && it->kind == job.kind) {
                it->num = job.num;
                it->text = job.text;
                return;
            }
        }
        m_jobs.push_back(std::move(job));
    }
    m_cv.notify_one();
}

void ParamWriter::clearPending()
{
    std::lock_guard<std::mutex> lk(m_mutex);
    m_jobs.clear();
}

void ParamWriter::waitIdle()
{
    std::unique_lock<std::mutex> lk(m_mutex);
    m_cv.wait(lk, [this] { return m_jobs.empty() && !m_busy; });
}

void ParamWriter::shutdown()
{
    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_running = false;
        m_jobs.clear();
    }
    m_cv.notify_all();
    wait();
}

/** 后台线程主循环：串行执行写任务；失败时把节点名和错误码发回界面。 */
void ParamWriter::run()
{
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(m_mutex);
            m_cv.wait(lk, [this] { return !m_running || !m_jobs.empty(); });
            if (!m_running && m_jobs.empty()) break;
            if (m_jobs.empty()) continue;
            job = m_jobs.front();
            m_jobs.pop_front();
            m_busy = true;
        }

        int ret = MV_OK;
        switch (job.kind) {
        case KFloat:   ret = MV_CC_SetFloatValue(job.cam, job.node.c_str(), static_cast<float>(job.num)); break;
        case KInt:     ret = MV_CC_SetIntValueEx(job.cam, job.node.c_str(), static_cast<int>(job.num)); break;
        case KBool:    ret = MV_CC_SetBoolValue(job.cam, job.node.c_str(), job.num != 0.0); break;
        case KEnum:    ret = MV_CC_SetEnumValue(job.cam, job.node.c_str(), static_cast<unsigned>(job.num)); break;
        case KEnumStr: ret = MV_CC_SetEnumValueByString(job.cam, job.node.c_str(), job.text.c_str()); break;
        case KCommand: ret = MV_CC_SetCommandValue(job.cam, job.node.c_str()); break;
        }

        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_busy = false;
        }
        m_cv.notify_all();

        if (ret != MV_OK)
            emit writeFailed(QString::fromUtf8(job.node.c_str()), ret);
    }
}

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
 * 保存图片到指定路径。
 *
 * 不能用 cv::imwrite(path.toStdString(), ...)：OpenCV 在 Windows 上按 ANSI 处理路径，
 * 中文/日文等非 ASCII 目录会直接写失败（而且不报错），表现为“点了拍照但目录里没有文件”。
 * 这里先用 OpenCV 编码到内存，再用 QFile 写盘，QFile 走 Unicode 路径，中文目录也正常。
 */
static bool saveImageUnicode(const QString& path, const cv::Mat& img)
{
    if (img.empty()) return false;

    QString ext = QFileInfo(path).suffix().toLower();
    if (ext.isEmpty()) ext = QStringLiteral("jpg");
    const std::string cvExt = "." + ext.toStdString();

    std::vector<uchar> buf;
    if (!cv::imencode(cvExt, img, buf)) return false;

    QFile f(path);
    if (!f.open(QIODevice::WriteOnly)) return false;
    const qint64 written = f.write(reinterpret_cast<const char*>(buf.data()),
                                   static_cast<qint64>(buf.size()));
    f.close();
    return written == static_cast<qint64>(buf.size());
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

/** 界面画完一帧预览后回调，允许采集线程继续送下一帧预览。 */
void GrabThread::previewHandled()
{
    m_previewBusy = false;
}

/** 卡片尺寸变化时更新预览目标大小（只写原子量，可从 UI 线程随时调用）。 */
void GrabThread::setPreviewSize(const QSize& size)
{
    m_previewW = qMax(1, size.width());
    m_previewH = qMax(1, size.height());
}

/** 拍照：只要下一整帧。 */
void GrabThread::requestFullFrame()
{
    m_fullOnce = true;
}

/** 录像：持续要整帧；停止后恢复“只送预览”，省掉整帧转换和拷贝。 */
void GrabThread::setWantFull(bool on)
{
    m_wantFull = on;
}

/** 开关“采集线程自己软触发”（相机处于 TriggerMode=On 时必须开启，否则拿不到图）。 */
void GrabThread::setSelfTrigger(bool on, int intervalMs)
{
    m_triggerMs = qMax(20, intervalMs);
    m_selfTrigger = on;
}

/** 拍照期间暂停预览触发：相机不再出预览帧，带宽全留给照片。 */
void GrabThread::setPreviewPaused(bool on)
{
    m_previewPaused = on;
}

/**
 * 反复丢帧直到出现一次超时（说明队列空了、也没有正在传的帧）。
 * 只在拍照前调用：预览暂停后最多几十毫秒就会静默，之后触发的这一帧
 * 一定是“按下按钮之后”曝光的新画面，不会混进旧的预览帧。
 */
void GrabThread::drainUntilQuiet(int maxMs)
{
    QElapsedTimer t;
    t.start();
    while (m_running && t.elapsed() < maxMs) {
        MV_FRAME_OUT stale = {0};
        if (MV_CC_GetImageBuffer(m_cam, &stale, 30) != MV_OK)
            break;   // 30ms 没有新帧 -> 已经清干净
        MV_CC_FreeImageBuffer(m_cam, &stale);
    }
}

/** 设置本次拍照的绝对触发时刻（0 表示立即，不等待）。 */
void GrabThread::setShotDeadline(qint64 steadyMs)
{
    m_shotDeadlineMs = steadyMs;
}

/**
 * 拍照期间临时打开本机链路限速（200Mbps）。
 *
 * 注意这里不是让某一台“独占”千兆口：批量拍照时四路是同时在传的。
 * 之所以不缺包，是因为四台各自封顶 200Mbps，合计 800Mbps < 1000Mbps，
 * 链路总需求小于容量，交换机不会因为瞬时打满而丢包。
 * 限速只影响这一帧传完的时间（5MP 约 200ms），不影响曝光和画质。
 * 拍完立刻关闭限速，让预览重新跑满。
 */
void GrabThread::applyShotLinkLimit(bool on)
{
    if (!m_limitSupported) return;
    MV_CC_SetBoolValue(m_cam, "DeviceLinkThroughputLimitMode", on);
    if (on)
        MV_CC_SetIntValueEx(m_cam, "DeviceLinkThroughputLimit", m_shotLimitBps);
}

/**
 * 采集线程主循环（每台相机一个实例）。
 *
 * 相机在打开时被设为软触发（TriggerMode=On / TriggerSource=Software），
 * 因此“什么时候出图”完全由本线程决定：
 *   - 预览：按 m_triggerMs 间隔自动触发，尽量跑高（默认 40ms -> 25fps），
 *     预览允许丢包/掉帧，以画面跟手为优先；
 *   - 拍照：界面置 m_fullOnce，本线程限速 -> 清场 -> 触发 -> 取帧，
 *     这一帧独占带宽并校验丢包，保证照片完整。
 *
 * 另一条关键优化：**不为不需要的帧做转换**。
 * 相机原始帧（Mono/Bayer）转 BGR8 是整条链路最耗 CPU 的一步，多路并发时
 * 会把所有核心吃满，连 UI 线程都抢不到 CPU，表现为“画面出来后整个窗口卡死”。
 */
void GrabThread::run()
{
    QElapsedTimer fpsTimer;
    QElapsedTimer clock;
    fpsTimer.start();
    clock.start();

    qint64 lastPreviewMs = -kPreviewIntervalMs;
    qint64 lastTriggerMs = -100000;
    int received = 0;   // 相机实际收到的帧数（用于显示真实帧率）

    while (m_running) {
        // 拍照请求优先
        const bool snapshot = m_fullOnce.exchange(false);

        if (snapshot) {
            // 首次拍照时探测本机是否支持链路限速节点，并算出实际可用的限速值
            if (!m_limitProbed) {
                MVCC_INTVALUE_EX range = {0};
                if (MV_CC_GetIntValueEx(m_cam, "DeviceLinkThroughputLimit", &range) == MV_OK) {
                    m_limitSupported = true;
                    m_shotLimitBps = static_cast<int>(
                        std::min<int64_t>(std::max<int64_t>(200LL * 1000 * 1000, range.nMin),
                                          range.nMax));
                }
                // 等帧超时按帧大小自适应：200Mbps 下传输时间 = 帧字节 / 25MB/s，
                // 取 2 倍余量；高像素相机（如 2000 万像素）不会被 1 秒超时误判为失败。
                MVCC_INTVALUE_EX payload = {0};
                if (MV_CC_GetIntValueEx(m_cam, "PayloadSize", &payload) == MV_OK
                    && payload.nCurValue > 0) {
                    const double needMs = payload.nCurValue / 25000000.0 * 1000.0 * 2.0;
                    m_shotTimeoutMs = qBound(1000, static_cast<int>(needMs), 5000);
                }
                m_limitProbed = true;
            }

            // 拍照四步：清场 -> 限速 -> 对齐时刻 -> 触发。
            // 1) 清场：把队列里的旧帧和仍在传输的预览帧全部丢完（最多等 400ms），
            //    保证后面拿到的不是按钮按下前的旧画面；
            // 2) 限速：四台各封顶 200Mbps，合计 800Mbps 小于千兆口容量，
            //    链路不会被打满，也就不会因为瞬时拥塞缺包；单帧约 200ms（5MP）。
            // 3) 对齐：批量拍照时四路睡到同一个绝对时刻再触发，曝光差只有毫秒级。
            drainUntilQuiet(400);
            applyShotLinkLimit(true);

            const qint64 deadline = m_shotDeadlineMs.load();
            if (deadline > 0) {
                // Windows 的 sleep 精度只有 ~15ms，最后 3ms 改为自旋，
                // 让四路的触发真正落在同一毫秒内（曝光差在 1ms 量级）。
                qint64 remain = deadline - steadyNowMs();
                if (remain > 0 && remain < 3000) {
                    if (remain > 3)
                        QThread::msleep(static_cast<unsigned long>(remain - 3));
                    while (steadyNowMs() < deadline)
                        QThread::yieldCurrentThread();
                }
            }
        }
        if (m_selfTrigger.load() &&
            (snapshot || (!m_previewPaused.load()
                          && clock.elapsed() - lastTriggerMs >= m_triggerMs.load()))) {
            MV_CC_SetCommandValue(m_cam, "TriggerSoftware");
            lastTriggerMs = clock.elapsed();
        }

        MV_FRAME_OUT info = {0};
        // 触发模式下用短超时轮询，保证 stop() 及时退出；
        // 拍照那一帧等久一点（链路限速后单帧可能要上百毫秒才收完）。
        const unsigned int timeout = snapshot ? static_cast<unsigned int>(m_shotTimeoutMs) : 30;
        if (MV_CC_GetImageBuffer(m_cam, &info, timeout) != MV_OK) {
            // 没取到（超时/断线）：先把预览带宽恢复，等界面决定是否重拍
            if (snapshot) applyShotLinkLimit(false);
            continue;
        }

        ++received;

        // nLostPacket = 本帧缺包数。不为 0 说明链路瞬时不够，图像会有撕裂/错位。
        const int lostPackets = static_cast<int>(info.stFrameInfo.nLostPacket);
        const bool wantFull = m_wantFull.load() || snapshot;
        const bool previewDue = (clock.elapsed() - lastPreviewMs) >= kPreviewIntervalMs;

        if (!wantFull && !previewDue) {
            // 这一帧既不用录像也不用预览：直接还回 SDK，跳过最贵的像素转换
            MV_CC_FreeImageBuffer(m_cam, &info);
        } else {
            const int w = info.stFrameInfo.nWidth;
            const int h = info.stFrameInfo.nHeight;
            cv::Mat img;

            if (info.stFrameInfo.enPixelType == PixelType_Gvsp_BGR8_Packed) {
                // 相机已是 BGR8，直接用 SDK 缓冲构造 Mat 再 clone，
                // clone 是必须的：缓冲归还后内存会被 SDK 复用。
                img = cv::Mat(h, w, CV_8UC3, info.pBufAddr).clone();
            } else {
                // 其它格式（Mono8 / Bayer / RGB8 ...）由 SDK 统一转成 BGR8，
                // 这样界面、录像、存图只用处理一种格式。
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

            if (!img.empty()) {
                // 整帧：拍照/录像用（带上丢包数，界面据此决定是否重拍）
                if (wantFull)
                    emit fullFrameReady(m_id, img, lostPackets);

                // 预览：先缩到卡片尺寸，界面只处理小图；界面还没画完上一帧就跳过
                if (previewDue && !m_previewBusy.exchange(true)) {
                    lastPreviewMs = clock.elapsed();
                    const int pw = m_previewW.load();
                    const int ph = m_previewH.load();
                    cv::Mat small = img;
                    if (pw > 0 && ph > 0 && (img.cols > pw || img.rows > ph)) {
                        const double s = std::min(static_cast<double>(pw) / img.cols,
                                                  static_cast<double>(ph) / img.rows);
                        cv::resize(img, small,
                                   cv::Size(qMax(1, static_cast<int>(img.cols * s)),
                                            qMax(1, static_cast<int>(img.rows * s))),
                                   cv::INTER_NEAREST);
                    }
                    emit previewReady(m_id, small);
                }
            }
        }

        // 拍照这一帧已处理完（含缺包帧）：立刻恢复预览带宽，预览继续跑满
        if (snapshot) applyShotLinkLimit(false);

        // 每满 1 秒上报一次相机实际帧率（用收到的帧数统计，不受预览限流影响）
        const double sec = fpsTimer.elapsed() / 1000.0;
        if (sec >= 1.0) {
            emit fpsChanged(m_id, received / sec);
            fpsTimer.restart();
            received = 0;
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

/**
 * 尺寸变化时把图像区大小告诉采集线程。
 * 采集线程据此把原始整帧缩小到该尺寸再送显，界面端不再处理大图。
 */
void CameraTile::resizeEvent(QResizeEvent* event)
{
    QFrame::resizeEvent(event);
    if (view)
        emit previewSizeChanged(m_id, view->size());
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
    // 参数快照同样跨线程传递
    qRegisterMetaType<CamParams>("CamParams");

    setWindowTitle(QStringLiteral("多相机控制 - 海康 MVS"));
    resize(1500, 900);   // 默认 2 列预览，4 路时为 2x2 布局

    buildUi();
    buildTabs();

    // 恢复上次使用的批量保存目录，避免每次拍照都弹目录选择框
    m_snapDir = QSettings(QStringLiteral("HikRobot"), QStringLiteral("MultiCameraPro"))
                    .value(QStringLiteral("snapDir")).toString();
    updateSnapDirLabel();

    enumDevices();
    updateActionState();
    statusBar()->showMessage(QStringLiteral("就绪"));

    // ---- 参数异步写入线程 ----
    m_writer = new ParamWriter(this);
    connect(m_writer, &ParamWriter::writeFailed, this, [this](const QString& node, int code) {
        m_labelStatus->setText(QStringLiteral("写入 %1 失败: 0x%2")
            .arg(node).arg(static_cast<unsigned>(code), 0, 16));
    });
    m_writer->start();

    // ---- 滑条防抖：拖动过程中只记录，停手 120ms 后才真正下发 ----
    m_expDebounce = new QTimer(this);
    m_expDebounce->setSingleShot(true);
    m_expDebounce->setInterval(120);
    connect(m_expDebounce, &QTimer::timeout, this, [this] {
        if (activeOpen()) m_writer->floatValue(activeHandle(), "ExposureTime",
                                              static_cast<float>(m_slideExp->value()));
    });

    m_gainDebounce = new QTimer(this);
    m_gainDebounce->setSingleShot(true);
    m_gainDebounce->setInterval(120);
    connect(m_gainDebounce, &QTimer::timeout, this, [this] {
        if (activeOpen()) m_writer->floatValue(activeHandle(), "Gain",
                                              static_cast<float>(m_slideGain->value()));
    });

    // ---- 拍照超时保护 ----
    // 触发模式下相机若因断线/丢包一直不返回整帧，不能让预览永久停住，
    // 也不能让“批量拍照”一直停在 x/4，这里统一兜底：放弃本次请求并恢复预览。
    m_snapTimeout = new QTimer(this);
    m_snapTimeout->setSingleShot(true);
    connect(m_snapTimeout, &QTimer::timeout, this, [this] {
        int dropped = 0;
        for (auto& c : m_cams) {
            if (!c->pendingSnapPath.isEmpty()) {
                qDebug() << "[snap]" << c->serial << "等待整帧超时，放弃" << c->pendingSnapPath;
                c->pendingSnapPath.clear();
                c->snapRetry = 0;
                ++dropped;
            }
            if (c->grab) c->grab->setPreviewPaused(false);
        }
        if (m_snapAllPending > 0) {
            m_snapAllFailed += m_snapAllPending;
            m_snapAllPending = 0;
            m_labelStatus->setText(
                QStringLiteral("批量拍照超时: 成功 %1/%2 张，%3 张未取到完整帧")
                    .arg(m_snapAllDone).arg(m_snapAllTotal).arg(m_snapAllFailed));
        } else if (dropped > 0) {
            m_labelStatus->setText(QStringLiteral("拍照超时: 未取到完整帧，已放弃"));
        }

        // 超时也要把批次状态收尾，否则连点排队会卡住
        m_snapBatchActive = false;
        if (m_snapQueue > 0) {
            startSnapAllBatch();
            m_labelStatus->setText(
                QStringLiteral("%1  |  正在拍下一组（剩余 %2 组）")
                    .arg(m_labelStatus->text()).arg(m_snapQueue));
        }
    });

    // ---- 诊断：界面卡顿监测 ----
    // 每 200ms 打一次点，如果实际间隔明显超过 200ms，说明 UI 线程被某段同步代码堵住了。
    // 输出在 VS 的“输出”窗口里，用来定位卡顿到底发生在哪一步。
    auto* lagTimer = new QTimer(this);
    lagTimer->setInterval(200);
    connect(lagTimer, &QTimer::timeout, this, [] {
        static qint64 last = QDateTime::currentMSecsSinceEpoch();
        const qint64 now = QDateTime::currentMSecsSinceEpoch();
        const qint64 lag = now - last - 200;
        last = now;
        if (lag > 250)
            qDebug() << "[UI] 事件循环被阻塞约" << lag << "ms";
    });
    lagTimer->start();
}

/** 析构时务必关闭所有相机：先停线程再关句柄，防止线程访问已销毁的句柄。 */
MultiCameraWindow::~MultiCameraWindow()
{
    closeAllCameras();
    if (m_writer) m_writer->shutdown();   // 所有相机都关了，写线程也该退出
}

/**
 * 搭建主界面骨架。
 * 整体布局：左侧（设备表 + 当前相机条 + 预览网格 + 控制按钮） | 右侧（参数页 Tab）。
 * 这里只创建控件并连信号，控件初值由后台读取的 applyParams() 统一回填。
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
    // 「单张拍摄」在触发模式下意义不大（预览本身就是触发帧），按要求隐藏
    m_btnShot->setVisible(false);
    // 这三个按钮都作用于“当前相机”，没有选中相机时禁用
    m_btnShot->setEnabled(false);
    m_btnSnap->setEnabled(false);
    m_btnRec->setEnabled(false);
    hbox->addWidget(btnOpen);
    hbox->addWidget(btnClose);
    hbox->addWidget(m_btnShot);   // 已隐藏，布局不会为它留空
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
    m_btnSnapAll->setToolTip(
        QStringLiteral("点一次拍一组（每台一张完整帧），连点会排队逐组拍摄，质量不受影响"));
    batchBar->addWidget(m_btnSnapAll);
    batchBar->addWidget(m_btnTrigAll);
    batchBar->addWidget(m_btnApplyAll);

    // 保存目录：选一次即可，之后每次「全部拍照」直接存到这里
    batchBar->addSpacing(12);
    m_btnSnapDir = new QPushButton(QStringLiteral("保存目录"), this);
    m_labelSnapDir = new QLabel(QStringLiteral("未选择"), this);
    m_labelSnapDir->setMaximumWidth(260);
    batchBar->addWidget(m_btnSnapDir);
    batchBar->addWidget(m_labelSnapDir);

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
    connect(m_btnSnapAll, &QPushButton::clicked, this, &MultiCameraWindow::requestSnapAll);
    connect(m_btnSnapDir, &QPushButton::clicked, this, &MultiCameraWindow::chooseSnapDir);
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
 * 所有参数控件都只作用于“当前相机”（m_active），切换相机时由后台线程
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

    // 只有“触发模式 + 软件触发源”时才允许点这个按钮，状态由 applyParams()/槽函数维护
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
    //   2) m_updating 判断是不是 applyParams() 正在回填控件（是则忽略，避免死循环）；
    //   3) 写节点后调用 report() 汇报错误，必要时 startParamRefresh() 重新读取真实值。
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
        startParamRefresh();   // 相机可能自动修正参数，后台重新读回真实值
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
        startParamRefresh();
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
        startParamRefresh();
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
        startParamRefresh();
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

    // 切换 R/G/B 通道后，BalanceRatio 的范围/当前值会变；交给后台线程重新读取
    connect(m_cmbBalanceSel, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
        if (!activeOpen() || m_updating) return;
        report(setEnumNode("BalanceRatioSelector", m_cmbBalanceSel->currentData().toUInt()), QStringLiteral("白平衡通道"));
        startParamRefresh();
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
        startParamRefresh();
    });
    connect(btnScpd, &QPushButton::clicked, this, [this] {
        if (!activeOpen()) return;
        applyStructural([this] { report(setIntNode("GevSCPD", m_spinScpd->value()), QStringLiteral("设置包间隔")); });
        startParamRefresh();
    });
    connect(btnInfo, &QPushButton::clicked, this, [this] { startParamRefresh(); });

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
        startParamRefresh();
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
    QElapsedTimer openTimer;   // 诊断：分别统计各步耗时（输出到 VS 输出窗口）
    openTimer.start();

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
    qDebug() << "[open]" << cs->serial << "OpenDevice 耗时" << openTimer.restart() << "ms";

    // ---------- 默认参数 ----------
    MV_CC_SetIntValue(handle, "GevHeartbeatTimeout", 3000);          // GigE 心跳超时(ms)，断网时相机会自动释放
    MV_CC_SetEnumValue(handle, "ExposureAuto", 0);                   // 关自动曝光，改用固定曝光
    MV_CC_SetEnumValue(handle, "GainAuto", 0);                       // 关自动增益
    MV_CC_SetFloatValue(handle, "ExposureTime", 5000.0f);            // 5ms，室内常见亮度下的安全值
    MV_CC_SetFloatValue(handle, "Gain", 0.0f);

    // ---------- 带宽策略：预览跑满，拍照临时限速 ----------
    // 预览允许丢包/掉帧，所以这里不限制链路，让画面尽量跟手；
    // 拍照时由采集线程把限速临时打开（200Mbps/台），保证那一帧不吃丢包。
    // 部分型号没有该节点，此时拍照只能靠“暂停预览 + 缺包重拍”兜底。
    {
        MVCC_INTVALUE_EX range = {0};
        if (MV_CC_GetIntValueEx(handle, "DeviceLinkThroughputLimit", &range) == MV_OK) {
            MV_CC_SetBoolValue(handle, "DeviceLinkThroughputLimitMode", false);
            qDebug() << "[open]" << cs->serial << "预览不限速（拍照时临时限速 200Mbps）";
        } else {
            qDebug() << "[open]" << cs->serial << "该型号无链路限速节点，拍照靠暂停预览+缺包重拍保证";
        }
    }

    // ---------- 触发模式：只有被触发时才出图 ----------
    MV_CC_SetEnumValue(handle, "TriggerMode", 1);
    MV_CC_SetEnumValue(handle, "TriggerSource", 7);   // 7 = Software 软触发
    qDebug() << "[open]" << cs->serial << "默认参数 耗时" << openTimer.restart() << "ms";

    // 开始取流：成功后采集线程才能取到图像缓冲
    ret = MV_CC_StartGrabbing(handle);
    if (ret != MV_OK) {
        MV_CC_CloseDevice(handle);
        MV_CC_DestroyHandle(handle);
        m_labelStatus->setText(QStringLiteral("开始采集失败: 0x%1")
            .arg(static_cast<unsigned>(ret), 0, 16));
        return;
    }
    qDebug() << "[open]" << cs->serial << "StartGrabbing 耗时" << openTimer.restart() << "ms";

    cs->cam = handle;
    cs->open = true;

    // ---------- 画面卡片 ----------
    const QString title = QString("%1  %2").arg(cs->model, cs->serial);
    cs->tile = new CameraTile(cs->id, title, m_previewHost);
    // 点卡片 -> 切换“当前相机”（参数页跟着切）
    connect(cs->tile, &CameraTile::clicked, this, [this](int id) {
        selectCamera(findSessionById(id));
    });
    // 卡片尺寸变化 -> 通知采集线程调整预览缩放尺寸
    connect(cs->tile, &CameraTile::previewSizeChanged,
            this, &MultiCameraWindow::onPreviewSizeChanged);

    m_cams.push_back(std::move(cs));
    reflowTiles();                     // 按新路数重排预览网格

    startGrabThread(m_cams.back().get());
    refreshActiveCombo();

    updateActionState();

    // 打开后自动设为当前相机，便于立即调参。
    // 批量打开时由 onOpenAll 在全部完成后统一选中，避免每台都做一次全量参数回填。
    if (!m_batchOpening) {
        m_labelStatus->setText(QStringLiteral("已打开: %1").arg(title));
        selectCamera(m_cams.back().get());
    }
}

/**
 * 关闭一台相机并释放全部资源。
 * 顺序很重要：先停采集线程（等待其真正退出）再停流/关句柄，
 * 否则线程可能访问已经销毁的句柄而崩溃。
 */
void MultiCameraWindow::closeCamera(CameraSession* cs)
{
    if (!cs) return;

    // 后台参数读取可能还在用这个句柄：先让它结束，并让在途结果失效
    ++m_paramToken;
    if (m_reader) {
        m_reader->wait();
        m_reader = nullptr;
    }

    // 异步写入队列里可能还有针对这个句柄的任务：清掉并等当前写完成
    if (m_writer) {
        m_writer->clearPending();
        m_writer->waitIdle();
    }

    stopGrabThread(cs);   // 内部会 stop + wait，确保线程已退出

    // 若还在录像先收尾，避免 mp4 文件损坏/句柄泄漏
    cs->pendingRecordPath.clear();
    cs->pendingSnapPath.clear();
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
    // 跨线程信号：采集线程发出，槽在主线程执行（Qt 自动排队）
    connect(cs->grab, &GrabThread::previewReady, this, &MultiCameraWindow::onPreview);
    connect(cs->grab, &GrabThread::fullFrameReady, this, &MultiCameraWindow::onFullFrame);
    connect(cs->grab, &GrabThread::fpsChanged, this, &MultiCameraWindow::onFps);
    // 告诉采集线程第一版的预览尺寸，之后卡片尺寸变化时会持续更新
    if (cs->tile && cs->tile->view)
        cs->grab->setPreviewSize(cs->tile->view->size());
    // 相机是软触发模式，由采集线程自己周期性触发取预览。
    // 预览以“跟手”为优先：每 40ms 触发一次（目标 25fps），链路扛不住就自然丢帧，
    // 不做任何限速；真正要保证质量的拍照会在触发前临时限速并校验丢包。
    cs->grab->setSelfTrigger(true, 40);
    qDebug() << "[open]" << cs->serial << "预览触发间隔 40ms（目标 25fps，允许丢帧）";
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

    startParamRefresh();   // 后台读回该相机的参数并回填（不阻塞界面）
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

/**
 * 一键打开所有枚举到的相机；已打开的会被跳过。
 *
 * openCamera 里的建句柄/开设备/开流都是同步的 SDK 调用，全部在 UI 线程执行，
 * 如果逐台打开还逐台刷新参数页，界面会明显“假死”。因此这里做三件事：
 *   1) 打开过程中不切换当前相机（省掉每台一次、约数十条 SDK 读参数的回填）；
 *   2) 每台开始前只处理绘制事件并更新状态栏，让窗口能刷新进度、但不接受鼠标键盘，
 *      避免打开过程中用户再次点击造成重入；
 *   3) 全部结束后只选中一次，统一回填参数页。
 */
void MultiCameraWindow::onOpenAll()
{
    if (m_deviceRows.empty()) return;

    const int total = static_cast<int>(m_deviceRows.size());
    CameraSession* lastOpened = nullptr;

    m_batchOpening = true;
    QApplication::setOverrideCursor(Qt::WaitCursor);

    for (int i = 0; i < total; ++i) {
        const int devIdx = m_deviceRows[i];
        if (findSessionByDevice(devIdx)) continue;   // 已打开的直接跳过

        m_labelStatus->setText(QStringLiteral("正在打开 %1/%2 ...").arg(i + 1).arg(total));
        // 只处理绘制类事件：窗口能重绘出进度，同时忽略鼠标键盘，避免重入
        QApplication::processEvents(QEventLoop::ExcludeUserInputEvents);

        const size_t before = m_cams.size();
        openCamera(devIdx);
        if (m_cams.size() > before) lastOpened = m_cams.back().get();

        // 再刷一次事件循环，让刚打开的卡片马上显示出来，而不是等全部打开完才出现
        QApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
    }

    QApplication::restoreOverrideCursor();
    m_batchOpening = false;

    // 全部结束后统一选中最后打开的一台（只回填一次参数页）
    if (lastOpened) selectCamera(lastOpened);

    m_labelStatus->setText(QStringLiteral("已打开 %1 台相机").arg(m_cams.size()));
    updateActionState();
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
 * 显示一路的预览图（主线程）。
 * 图像已经在采集线程里缩到卡片大小，这里只做一次 QImage->QPixmap 包装，
 * 单帧开销 1ms 以内，多路并行也不会拖垮 UI 线程。
 */
void MultiCameraWindow::onPreview(int cameraId, const cv::Mat& mat)
{
    CameraSession* cs = findSessionById(cameraId);
    if (!cs) return;

    if (cs->open && cs->tile && cs->tile->view && !mat.empty()) {
        // cv::Mat 的 BGR888 内存布局与 QImage::Format_BGR888 一致，可直接包装（不拷贝）
        QImage qimg(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step),
                    QImage::Format_BGR888);
        cs->tile->view->setPixmap(QPixmap::fromImage(qimg));
    }

    // 无论是否显示都要解锁，否则这一路会一直停在“忙”状态不再送预览
    if (cs->grab) cs->grab->previewHandled();
}

/**
 * 处理一路的整帧（主线程）。只有拍照或录像期间才会有整帧进来：
 * 1) 存一份到 cs->last，供录像/拍照使用；
 * 2) 录像：第一整帧到达时才按真实分辨率创建 VideoWriter，随后逐帧写入；
 * 3) 拍照：把这一帧写到待保存路径。
 */
void MultiCameraWindow::onFullFrame(int cameraId, const cv::Mat& mat, int lostPackets)
{
    CameraSession* cs = findSessionById(cameraId);
    if (!cs || mat.empty()) return;

    {
        std::lock_guard<std::mutex> lock(cs->mutex);
        cs->last = mat;
    }

    // ---------- 拍照校验：缺包的帧一律不保存 ----------
    // 缺包会让图像出现横条/错位/局部灰块，存下来就是废片。
    // 处理策略：丢帧后重新触发再取，最多 kSnapMaxRetry 次；仍缺包就放弃这一张并明确报错。
    if (!cs->pendingSnapPath.isEmpty() && lostPackets > 0) {
        if (cs->snapRetry < kSnapMaxRetry) {
            ++cs->snapRetry;
            qDebug() << "[snap]" << cs->serial << "本帧缺包" << lostPackets
                     << "，重拍第" << cs->snapRetry << "次";
            if (cs->grab) {
                cs->grab->setShotDeadline(0);   // 重拍不再对齐，立即触发
                cs->grab->requestFullFrame();
            }
            return;
        }
        const QString failedPath = cs->pendingSnapPath;
        cs->pendingSnapPath.clear();
        cs->snapRetry = 0;
        qDebug() << "[snap]" << cs->serial << "重拍" << kSnapMaxRetry
                 << "次仍缺包" << lostPackets << "，放弃保存" << failedPath;
        finishSnapOne(cs, false, failedPath);
        return;
    }

    // ---------- 录像：首帧到达后才建 writer ----------
    if (!cs->pendingRecordPath.isEmpty()) {
        const QString path = cs->pendingRecordPath;
        cs->pendingRecordPath.clear();

        // 用采集线程上报的实时帧率，避免在 UI 线程再读一次相机节点
        float fps = (cs->lastFps > 1.0) ? static_cast<float>(cs->lastFps) : 30.0f;

        cs->writer = new cv::VideoWriter(path.toStdString(),
            cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, mat.size());
        if (!cs->writer->isOpened()) {
            delete cs->writer;
            cs->writer = nullptr;
            cs->recording = false;
            if (cs->grab) cs->grab->setWantFull(false);
            if (cs == m_active) m_btnRec->setText(QStringLiteral("开始录像"));
            m_labelStatus->setText(QStringLiteral("录像文件打开失败"));
        }
    }

    if (cs->recording && cs->writer && cs->writer->isOpened())
        cs->writer->write(mat);

    // ---------- 拍照：确认是完整帧后才落盘 ----------
    if (!cs->pendingSnapPath.isEmpty()) {
        const QString path = cs->pendingSnapPath;
        cs->pendingSnapPath.clear();
        cs->snapRetry = 0;
        const bool ok = saveImageUnicode(path, mat);
        qDebug() << "[snap]" << cs->serial << "完整帧" << (ok ? "保存成功" : "保存失败") << path;
        finishSnapOne(cs, ok, path);
    }
}

/**
 * 一张照片结束时的统一收尾（成功、缺包放弃、写盘失败都走这里）。
 *
 * 要做三件事：
 * 1) 恢复预览触发（拍照期间所有相机都被暂停了）；
 * 2) 若没有其他相机还在等照片，就全部恢复，避免单张拍照把其他路的预览永久停住；
 * 3) 维护批量拍照的进度和最终结果，失败数单独统计。
 */
void MultiCameraWindow::finishSnapOne(CameraSession* cs, bool ok, const QString& path)
{
    bool anyPending = false;
    for (auto& c : m_cams)
        if (!c->pendingSnapPath.isEmpty()) { anyPending = true; break; }

    if (!anyPending) {
        if (m_snapTimeout) m_snapTimeout->stop();
        // 还有排队中的下一组时不用恢复预览：紧接着又会暂停，来回切换没有意义
        if (m_snapQueue == 0) {
            for (auto& c : m_cams)
                if (c->grab) c->grab->setPreviewPaused(false);
        }
    }

    if (m_snapAllPending > 0) {
        --m_snapAllPending;
        if (ok) ++m_snapAllDone; else ++m_snapAllFailed;

        if (m_snapAllPending == 0) {
            m_snapBatchActive = false;

            QString result;
            if (m_snapAllFailed == 0)
                result = QStringLiteral("本组完成: %1 张，全部为完整帧").arg(m_snapAllDone);
            else
                result = QStringLiteral("本组完成: 成功 %1/%2 张，%3 张缺包未保存")
                             .arg(m_snapAllDone).arg(m_snapAllTotal).arg(m_snapAllFailed);

            // 连点排队：本组结束立刻开始下一组（每组都会重新清场、对齐、校验）
            if (m_snapQueue > 0) {
                startSnapAllBatch();
                m_labelStatus->setText(
                    QStringLiteral("%1  |  正在拍下一组（剩余 %2 组）")
                        .arg(result).arg(m_snapQueue));
            } else {
                m_labelStatus->setText(result);
            }
        } else {
            m_labelStatus->setText(QStringLiteral("批量拍照: %1/%2（排队 %3 组）")
                .arg(m_snapAllTotal - m_snapAllPending).arg(m_snapAllTotal).arg(m_snapQueue));
        }
    } else if (ok) {
        m_labelStatus->setText(QStringLiteral("已保存: %1").arg(path));
        if (m_snapQueue > 0) startSnapAllBatch();   // 单张拍完后继续排队的批量
    } else {
        m_labelStatus->setText(QStringLiteral("拍照失败: %1（连续缺包，未保存）")
            .arg(cs ? cs->serial : QString()));
        if (m_snapQueue > 0) startSnapAllBatch();
    }
}

/** 卡片尺寸变化：把新的预览大小通知给对应的采集线程。 */
void MultiCameraWindow::onPreviewSizeChanged(int cameraId, const QSize& size)
{
    CameraSession* cs = findSessionById(cameraId);
    if (cs && cs->grab && size.width() > 20 && size.height() > 20)
        cs->grab->setPreviewSize(size);
}

/** 更新某一路卡片右上角的实时帧率（相机实际收到的帧率）。 */
void MultiCameraWindow::onFps(int cameraId, double fps)
{
    CameraSession* cs = findSessionById(cameraId);
    if (!cs) return;
    cs->lastFps = fps;
    if (cs->tile)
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
 * 请求保存某一路的一帧整帧图片。
 *
 * 注意：不能直接取缓存（缓存只在拍照/录像时才更新，平时是空的），
 * 这里向采集线程要“下一整帧”，等它回传后在 onFullFrame 里落盘。
 * 这样界面线程完全不做转换，也不会阻塞。
 */
void MultiCameraWindow::saveSnap(CameraSession* cs, const QString& path, qint64 deadlineMs)
{
    if (!cs || !cs->open || !cs->grab) {
        m_labelStatus->setText(QStringLiteral("相机未打开，无法拍照"));
        return;
    }
    // 拍照期间暂停所有相机的预览触发：链路上只剩要拍的几帧，带宽全给照片，
    // 这是“截图不缺包”的关键。拍照结束后由 finishSnapOne 统一恢复。
    for (auto& c : m_cams)
        if (c->grab) c->grab->setPreviewPaused(true);
    if (m_snapTimeout) m_snapTimeout->start(15000);   // 15s 兜底，避免预览被永久暂停

    cs->pendingSnapPath = path;
    cs->snapRetry = 0;          // 新的一张，重拍计数归零

    // 批量拍照时四路共用同一个 deadline，采集线程会睡到那一刻再触发，
    // 这样四张照片的曝光时刻差在毫秒级；单张拍照 deadline=0，立即触发。
    cs->grab->setShotDeadline(deadlineMs);
    cs->grab->requestFullFrame();
}

/** 保存当前相机的一帧：弹保存对话框，文件名默认带序列号和时间戳。 */
void MultiCameraWindow::onSnap()
{
    if (!activeOpen()) return;
    if (m_snapAllPending > 0) {
        m_labelStatus->setText(QStringLiteral("批量拍照进行中，请稍候"));
        return;
    }
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("保存图片"),
        "snap_" + m_active->serial + "_" + QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss") + ".jpg",
        QStringLiteral("JPEG (*.jpg)"));
    if (path.isEmpty()) return;   // 用户取消
    saveSnap(m_active, path);
    m_labelStatus->setText(QStringLiteral("拍照: 等待整帧..."));
}

/**
 * 开始/停止某一路相机的录像。
 *
 * 开始时不立刻建 VideoWriter：此时还没有整帧，拿不到真实分辨率。
 * 先记下路径并让采集线程持续送整帧，第一帧到达后在 onFullFrame 里建 writer。
 */
void MultiCameraWindow::toggleRecord(CameraSession* cs)
{
    if (!cs || !cs->open || !cs->grab) return;

    if (!cs->recording) {
        const QString path = QFileDialog::getSaveFileName(
            this, QStringLiteral("录制视频"),
            "rec_" + cs->serial + "_" + QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss") + ".mp4",
            QStringLiteral("MP4 (*.mp4)"));
        if (path.isEmpty()) return;

        cs->pendingRecordPath = path;
        cs->recording = true;
        cs->grab->setWantFull(true);   // 开始索取整帧
        if (cs == m_active) {
            m_btnRec->setText(QStringLiteral("停止录像"));
            m_labelStatus->setText(QStringLiteral("状态: 录像中..."));
        }
    } else {
        // 停止：release 会把 mp4 索引写完，避免文件无法播放
        cs->recording = false;
        cs->pendingRecordPath.clear();
        if (cs->grab) cs->grab->setWantFull(false);   // 恢复只送预览
        if (cs->writer) {
            cs->writer->release();
            delete cs->writer;
            cs->writer = nullptr;
        }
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

/**
 * 选择批量保存目录。
 * 选一次后记住（写入 QSettings），以后点「全部拍照」直接存这里，不再弹框。
 */
void MultiCameraWindow::chooseSnapDir()
{
    const QString dir = QFileDialog::getExistingDirectory(
        this, QStringLiteral("选择批量保存目录"),
        m_snapDir.isEmpty() ? QString() : m_snapDir);
    if (dir.isEmpty()) return;

    m_snapDir = dir;
    QSettings(QStringLiteral("HikRobot"), QStringLiteral("MultiCameraPro"))
        .setValue(QStringLiteral("snapDir"), dir);
    updateSnapDirLabel();
    m_labelStatus->setText(QStringLiteral("批量保存目录: %1").arg(dir));
}

/** 刷新目录显示：中间省略，悬停可看到完整路径。 */
void MultiCameraWindow::updateSnapDirLabel()
{
    if (!m_labelSnapDir) return;

    if (m_snapDir.isEmpty()) {
        m_labelSnapDir->setText(QStringLiteral("未选择"));
        m_labelSnapDir->setToolTip(QStringLiteral("点「保存目录」选择，选一次即可"));
        return;
    }
    const QFontMetrics fm(m_labelSnapDir->font());
    m_labelSnapDir->setText(fm.elidedText(m_snapDir, Qt::ElideMiddle, 250));
    m_labelSnapDir->setToolTip(m_snapDir);
}

/**
 * 「全部拍照」入口。
 *
 * - 还没选目录：先弹一次目录选择，选完记住；
 * - 之后每点一次 = 拍一组（每台相机一张完整帧），不再弹框；
 * - 连点时不会丢拍也不会降质量：当前组拍完自动开始下一组，
 *   每组都完整走「暂停预览 -> 清场 -> 统一时刻触发 -> 校验缺包 -> 重拍」流程。
 */
void MultiCameraWindow::requestSnapAll()
{
    if (m_cams.empty()) return;

    bool anyOpen = false;
    for (auto& c : m_cams)
        if (c->open) { anyOpen = true; break; }
    if (!anyOpen) {
        m_labelStatus->setText(QStringLiteral("没有已打开的相机"));
        return;
    }

    if (m_snapDir.isEmpty()) {
        chooseSnapDir();
        if (m_snapDir.isEmpty()) return;   // 用户取消
    }

    ++m_snapQueue;                        // 每次点击排一组
    if (!m_snapBatchActive) {
        startSnapAllBatch();
    } else {
        m_labelStatus->setText(
            QStringLiteral("已排队 %1 组，当前组拍完自动继续（每组均保证完整帧）")
                .arg(m_snapQueue));
    }
}

/** 从队列取一组开始拍摄：四路在同一时刻触发，各自独立校验缺包。 */
void MultiCameraWindow::startSnapAllBatch()
{
    if (m_snapQueue <= 0) return;
    --m_snapQueue;

    m_snapAllPending = 0;
    m_snapAllDone = 0;
    m_snapAllFailed = 0;
    m_snapAllTotal = 0;

    // 时间戳带毫秒，连续快速拍摄也不会重名
    const QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss_zzz");
    // 四路共用同一个触发时刻：留 300ms 给各线程把队列里的旧帧清干净
    const qint64 deadline = steadyNowMs() + 300;

    for (auto& c : m_cams) {
        if (!c->open) continue;
        // 文件名带序列号，保证多路不重名
        saveSnap(c.get(), m_snapDir + "/snap_" + c->serial + "_" + ts + ".jpg", deadline);
        ++m_snapAllPending;
        ++m_snapAllTotal;
    }

    if (m_snapAllTotal == 0) {
        m_snapBatchActive = false;
        m_labelStatus->setText(QStringLiteral("没有已打开的相机"));
        return;
    }

    m_snapBatchActive = true;
    m_labelStatus->setText(
        QStringLiteral("批量拍照: 已请求 %1 台，正在对齐触发...（排队 %2 组）")
            .arg(m_snapAllPending).arg(m_snapQueue));
}

/** 批量软触发：给每台已打开相机各发一次 TriggerSoftware（异步下发）。 */
void MultiCameraWindow::onSoftTriggerAll()
{
    int n = 0;
    for (auto& c : m_cams) {
        if (!c->open || !m_writer) continue;
        m_writer->command(c->cam, "TriggerSoftware");
        ++n;
    }
    m_labelStatus->setText(QStringLiteral("已向 %1 台相机下发软触发").arg(n));
}

/** 把当前曝光/增益滑条的值下发给所有已打开相机（多路亮度统一）。 */
void MultiCameraWindow::onApplyExpGainAll()
{
    const int exp = m_slideExp->value();
    const int gain = m_slideGain->value();
    int n = 0;
    for (auto& c : m_cams) {
        if (!c->open) continue;
        // 逐台异步下发，避免几路相机串行写把 UI 卡住
        if (m_writer) {
            m_writer->floatValue(c->cam, "ExposureTime", static_cast<float>(exp));
            m_writer->floatValue(c->cam, "Gain", static_cast<float>(gain));
        }
        ++n;
    }
    m_labelStatus->setText(QStringLiteral("已下发曝光%1us/增益%2dB 到 %3 台相机")
        .arg(exp).arg(gain).arg(n));
}

/**
 * 曝光滑条：标签实时更新；真正下发做 120ms 防抖 + 后台写入。
 * 拖动的过程中每动一格就发一次 GigE 写请求会排队卡顿，停手后再写一次即可。
 */
void MultiCameraWindow::onExp(int value)
{
    m_labelExp->setText(QString::number(value) + QStringLiteral("us"));
    if (!activeOpen() || m_updating) return;
    m_expDebounce->start();   // 重新计时，停手 120ms 后写一次
}

/** 增益滑条：同曝光，防抖 + 后台写入。 */
void MultiCameraWindow::onGain(int value)
{
    m_labelGain->setText(QString::number(value) + QStringLiteral("dB"));
    if (!activeOpen() || m_updating) return;
    m_gainDebounce->start();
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

    // 停流后控制通道空闲，这里必须同步写完再开流，否则参数会在开流后才生效
    m_syncWrite = true;
    fn();
    m_syncWrite = false;

    const int ret = MV_CC_StartGrabbing(cs->cam);
    if (ret != MV_OK) report(ret, QStringLiteral("重新开始采集"));
    startGrabThread(cs);   // 无论开流成功与否都恢复线程，保证界面还能继续显示/报错
}

// ============================================================
// 参数读取（后台线程）与回填
// ============================================================
namespace {

/** 读整型节点；失败时返回 ok=false。 */
NodeInt readIntNode(void* cam, const char* node)
{
    NodeInt r;
    MVCC_INTVALUE_EX v = {0};
    if (MV_CC_GetIntValueEx(cam, node, &v) == MV_OK) {
        r.ok = true;
        r.cur = static_cast<int>(v.nCurValue);
        r.min = static_cast<int>(v.nMin);
        r.max = static_cast<int>(v.nMax);
    }
    return r;
}

/** 读浮点节点；失败时返回 ok=false。 */
NodeFloat readFloatNode(void* cam, const char* node)
{
    NodeFloat r;
    MVCC_FLOATVALUE v = {0};
    if (MV_CC_GetFloatValue(cam, node, &v) == MV_OK) {
        r.ok = true;
        r.cur = v.fCurValue;
        r.min = v.fMin;
        r.max = v.fMax;
    }
    return r;
}

/** 读布尔节点；失败时返回 ok=false。 */
NodeBool readBoolNode(void* cam, const char* node)
{
    NodeBool r;
    bool v = false;
    if (MV_CC_GetBoolValue(cam, node, &v) == MV_OK) {
        r.ok = true;
        r.cur = v;
    }
    return r;
}

/** 读枚举节点，同时带回相机支持的全部取值。 */
NodeEnum readEnumNode(void* cam, const char* node)
{
    NodeEnum r;
    MVCC_ENUMVALUE v = {0};
    if (MV_CC_GetEnumValue(cam, node, &v) == MV_OK) {
        r.ok = true;
        r.cur = static_cast<int>(v.nCurValue);
        r.supported.assign(v.nSupportValue, v.nSupportValue + v.nSupportedNum);
    }
    return r;
}

}  // namespace

ParamReader::ParamReader(void* cam, int token, QObject* parent)
    : QThread(parent), m_cam(cam), m_token(token)
{
}

/**
 * 后台线程：把当前相机所有需要的节点读一遍。
 *
 * 这段代码原来跑在 UI 线程，实测一次要 7.7 秒（取流时每个 GigE 控制请求约 150ms），
 * 直接导致整个窗口假死。放到这里后 UI 线程完全不受影响。
 */
void ParamReader::run()
{
    CamParams p;
    void* cam = m_cam;

    // 采集
    p.width  = readIntNode(cam, "Width");
    p.height = readIntNode(cam, "Height");
    p.offsetX = readIntNode(cam, "OffsetX");
    p.offsetY = readIntNode(cam, "OffsetY");
    p.binning = readEnumNode(cam, "BinningHorizontal");
    p.decimation = readEnumNode(cam, "DecimationHorizontal");
    p.reverseX = readBoolNode(cam, "ReverseX");
    p.reverseY = readBoolNode(cam, "ReverseY");
    p.pixelFormat = readEnumNode(cam, "PixelFormat");
    p.frameRateEnable = readBoolNode(cam, "AcquisitionFrameRateEnable");
    p.frameRate = readFloatNode(cam, "AcquisitionFrameRate");

    // 曝光 / 增益 / 白平衡
    p.exposure = readFloatNode(cam, "ExposureTime");
    p.gain = readFloatNode(cam, "Gain");
    p.exposureAuto = readEnumNode(cam, "ExposureAuto");
    p.gainAuto = readEnumNode(cam, "GainAuto");
    p.balanceAuto = readEnumNode(cam, "BalanceWhiteAuto");
    p.balanceRatio = readIntNode(cam, "BalanceRatio");

    // 触发
    p.triggerMode = readEnumNode(cam, "TriggerMode");
    p.triggerSource = readEnumNode(cam, "TriggerSource");
    p.triggerDelay = readFloatNode(cam, "TriggerDelay");
    p.triggerCache = readBoolNode(cam, "TriggerCacheEnable");

    // 图像处理
    p.gammaEnable = readBoolNode(cam, "GammaEnable");
    p.gamma = readFloatNode(cam, "Gamma");
    p.blackLevelEnable = readBoolNode(cam, "BlackLevelEnable");
    p.blackLevel = readIntNode(cam, "BlackLevel");

    // 传输 / 设备信息
    p.packetSize = readIntNode(cam, "GevSCPSPacketSize");
    p.packetDelay = readIntNode(cam, "GevSCPD");
    p.userSet = readEnumNode(cam, "UserSetSelector");
    p.userSetDefault = readEnumNode(cam, "UserSetDefault");
    p.ipAddress = readIntNode(cam, "GevCurrentIPAddress");
    p.temperature = readFloatNode(cam, "DeviceTemperature");

    emit done(m_token, p);
}

/**
 * 请求刷新当前相机参数：起一个后台线程去读，读完在 onParamsReady 里回填。
 * 同一时间只允许一个读取线程（避免并发访问同一句柄）。
 */
void MultiCameraWindow::startParamRefresh()
{
    if (!activeOpen()) return;
    if (m_reader) {              // 一次只允许一个读取线程，避免并发访问同一句柄
        m_refreshAgain = true;   // 记下来，等这次读完再补一次
        return;
    }

    m_reader = new ParamReader(activeHandle(), ++m_paramToken);
    connect(m_reader, &ParamReader::done, this, &MultiCameraWindow::onParamsReady);
    connect(m_reader, &QThread::finished, m_reader, &QObject::deleteLater);
    m_reader->start();
}

/** 后台读取完成：丢弃过期结果，否则回填控件；期间又有请求则补做一次。 */
void MultiCameraWindow::onParamsReady(int token, const CamParams& params)
{
    m_reader = nullptr;              // 允许下一次刷新
    const bool again = m_refreshAgain;
    m_refreshAgain = false;

    if (token == m_paramToken && activeOpen())
        applyParams(params);

    if (again && activeOpen())
        startParamRefresh();
}

/**
 * 把参数快照回填到右侧控件。
 *
 * 这里只做纯界面赋值，不涉及任何 SDK 调用，所以不会被网络拖慢。
 * m_updating + QSignalBlocker 保证回填过程不会触发“写回相机”的槽函数。
 */
void MultiCameraWindow::applyParams(const CamParams& p)
{
    m_updating = true;

    // ---------- 采集参数 ----------
    if (p.width.ok) {
        QSignalBlocker b(m_spinWidth);
        m_spinWidth->setRange(p.width.min, p.width.max);
        m_spinWidth->setValue(p.width.cur);
    }
    if (p.height.ok) {
        QSignalBlocker b(m_spinHeight);
        m_spinHeight->setRange(p.height.min, p.height.max);
        m_spinHeight->setValue(p.height.cur);
    }
    if (p.offsetX.ok) {
        QSignalBlocker b(m_spinOffX);
        m_spinOffX->setRange(p.offsetX.min, p.offsetX.max);
        m_spinOffX->setValue(p.offsetX.cur);
    }
    if (p.offsetY.ok) {
        QSignalBlocker b(m_spinOffY);
        m_spinOffY->setRange(p.offsetY.min, p.offsetY.max);
        m_spinOffY->setValue(p.offsetY.cur);
    }
    if (p.binning.ok) {
        QSignalBlocker b(m_cmbBin);
        selectComboByData(m_cmbBin, p.binning.cur);
    }
    if (p.decimation.ok) {
        QSignalBlocker b(m_cmbDec);
        selectComboByData(m_cmbDec, p.decimation.cur);
    }
    if (p.reverseX.ok) {
        QSignalBlocker b(m_chkRevX);
        m_chkRevX->setChecked(p.reverseX.cur);
    }
    if (p.reverseY.ok) {
        QSignalBlocker b(m_chkRevY);
        m_chkRevY->setChecked(p.reverseY.cur);
    }

    // 像素格式：按相机支持列表重建
    if (p.pixelFormat.ok) {
        QSignalBlocker b(m_cmbPixelFormat);
        m_cmbPixelFormat->clear();
        for (const unsigned v : p.pixelFormat.supported) {
            m_cmbPixelFormat->addItem(pixName(v), v);
            if (static_cast<int>(v) == p.pixelFormat.cur)
                m_cmbPixelFormat->setCurrentIndex(m_cmbPixelFormat->count() - 1);
        }
    }

    if (p.frameRateEnable.ok) {
        QSignalBlocker b(m_chkRateLimit);
        m_chkRateLimit->setChecked(p.frameRateEnable.cur);
        m_spinRate->setEnabled(p.frameRateEnable.cur);
    }
    if (p.frameRate.ok) {
        QSignalBlocker b(m_spinRate);
        m_spinRate->setRange(p.frameRate.min, p.frameRate.max);
        m_spinRate->setValue(p.frameRate.cur);
    }

    // 曝光：滑条范围按相机能力收窄到 100us~50ms；范围异常时退回相机原始范围
    if (p.exposure.ok) {
        int lo = qMax(100, static_cast<int>(p.exposure.min));
        int hi = qMin(50000, static_cast<int>(p.exposure.max));
        const int cur = static_cast<int>(p.exposure.cur);
        if (hi <= lo) {
            lo = static_cast<int>(p.exposure.min);
            hi = static_cast<int>(p.exposure.max);
        }
        if (cur > hi) hi = cur;
        QSignalBlocker b(m_slideExp);
        m_slideExp->setRange(lo, hi);
        m_slideExp->setValue(qBound(lo, cur, hi));
        m_labelExp->setText(QString::number(cur) + QStringLiteral("us"));
    }
    if (p.gain.ok) {
        QSignalBlocker b(m_slideGain);
        m_slideGain->setRange(static_cast<int>(p.gain.min), static_cast<int>(p.gain.max));
        m_slideGain->setValue(static_cast<int>(p.gain.cur));
        m_labelGain->setText(QString::number(m_slideGain->value()) + QStringLiteral("dB"));
    }

    // ---------- 曝光 / 增益 / 白平衡 ----------
    if (p.exposureAuto.ok) {
        QSignalBlocker b(m_cmbExpAuto);
        selectComboByData(m_cmbExpAuto, p.exposureAuto.cur);
        m_slideExp->setEnabled(p.exposureAuto.cur == 0);
    }
    if (p.gainAuto.ok) {
        QSignalBlocker b(m_cmbGainAuto);
        selectComboByData(m_cmbGainAuto, p.gainAuto.cur);
        m_slideGain->setEnabled(p.gainAuto.cur == 0);
    }
    if (p.balanceAuto.ok) {
        QSignalBlocker b(m_cmbBalanceAuto);
        selectComboByData(m_cmbBalanceAuto, p.balanceAuto.cur);
    }
    if (p.balanceRatio.ok) {
        QSignalBlocker b(m_spinBalance);
        m_spinBalance->setRange(p.balanceRatio.min, p.balanceRatio.max);
        m_spinBalance->setValue(p.balanceRatio.cur);
    }

    // ---------- 触发 ----------
    if (p.triggerMode.ok) {
        QSignalBlocker b(m_cmbTrigMode);
        selectComboByData(m_cmbTrigMode, p.triggerMode.cur);
        m_btnSoftTrig->setEnabled(p.triggerMode.cur == 1);
    }
    if (p.triggerSource.ok) {
        QSignalBlocker b(m_cmbTrigSrc);
        m_cmbTrigSrc->clear();
        for (const unsigned v : p.triggerSource.supported) {
            QString name;
            switch (v) {
            case 0: name = QStringLiteral("Line0"); break;
            case 2: name = QStringLiteral("Line2"); break;
            case 4: name = QStringLiteral("Counter0"); break;
            case 7: name = QStringLiteral("Software"); break;
            default: name = QStringLiteral("值 %1").arg(v); break;
            }
            m_cmbTrigSrc->addItem(name, v);
            if (static_cast<int>(v) == p.triggerSource.cur)
                m_cmbTrigSrc->setCurrentIndex(m_cmbTrigSrc->count() - 1);
        }
    }
    if (p.triggerDelay.ok) {
        QSignalBlocker b(m_spinTrigDelay);
        m_spinTrigDelay->setRange(p.triggerDelay.min, qMin(p.triggerDelay.max, 2000000.0));
        m_spinTrigDelay->setValue(p.triggerDelay.cur);
    }
    if (p.triggerCache.ok) {
        QSignalBlocker b(m_chkTrigCache);
        m_chkTrigCache->setChecked(p.triggerCache.cur);
    }

    // ---------- 图像处理 ----------
    if (p.gammaEnable.ok) {
        QSignalBlocker b(m_chkGamma);
        m_chkGamma->setChecked(p.gammaEnable.cur);
        m_spinGamma->setEnabled(p.gammaEnable.cur);
    }
    if (p.gamma.ok) {
        QSignalBlocker b(m_spinGamma);
        m_spinGamma->setRange(p.gamma.min, p.gamma.max);
        m_spinGamma->setValue(p.gamma.cur);
    }
    if (p.blackLevelEnable.ok) {
        QSignalBlocker b(m_chkBlack);
        m_chkBlack->setChecked(p.blackLevelEnable.cur);
        m_spinBlack->setEnabled(p.blackLevelEnable.cur);
    }
    if (p.blackLevel.ok) {
        QSignalBlocker b(m_spinBlack);
        m_spinBlack->setRange(p.blackLevel.min, p.blackLevel.max);
        m_spinBlack->setValue(p.blackLevel.cur);
    }

    // ---------- 传输 / 设备 ----------
    if (p.packetSize.ok) {
        QSignalBlocker b(m_spinPacket);
        m_spinPacket->setRange(p.packetSize.min, p.packetSize.max);
        m_spinPacket->setValue(p.packetSize.cur);
    }
    if (p.packetDelay.ok) {
        QSignalBlocker b(m_spinScpd);
        m_spinScpd->setRange(p.packetDelay.min, p.packetDelay.max);
        m_spinScpd->setValue(p.packetDelay.cur);
    }
    if (p.userSet.ok) {
        QSignalBlocker b(m_cmbUserSet);
        selectComboByData(m_cmbUserSet, p.userSet.cur);
    }
    if (p.userSetDefault.ok) {
        QSignalBlocker b(m_cmbUserSetDefault);
        selectComboByData(m_cmbUserSetDefault, p.userSetDefault.cur);
    }

    // 设备信息：IP 与温度
    if (p.ipAddress.ok && m_active) {
        const unsigned int u = static_cast<unsigned int>(p.ipAddress.cur);
        m_active->ip = QString("%1.%2.%3.%4")
            .arg((u >> 24) & 0xff).arg((u >> 16) & 0xff)
            .arg((u >> 8) & 0xff).arg(u & 0xff);
    }
    if (m_active) {
        const QString temp = p.temperature.ok
            ? QString::number(p.temperature.cur, 'f', 1) + QStringLiteral(" ℃")
            : QStringLiteral("--");
        m_labelInfo->setText(
            QStringLiteral("<b>型号：</b>%1<br><b>序列号：</b>%2<br><b>IP：</b>%3<br><b>温度：</b>%4")
                .arg(m_active->model).arg(m_active->serial).arg(m_active->ip).arg(temp));
    }

    m_updating = false;   // 回填结束，重新允许用户操作写参数
}

// ============================================================
// 节点写入封装（作用于当前相机）
// ============================================================
// 下面几个函数把“当前相机句柄 + 节点名 + 值”封装成一行调用：
// 没有当前相机时统一返回 -1（非 MV_OK）。
//
// 默认走异步：只把任务丢给 ParamWriter 就返回，UI 线程不会被 GigE 控制请求卡住。
// 结构型参数（分辨率/像素格式/参数组等）必须在停流后、开流前完成，所以
// applyStructural 内部会临时把 m_syncWrite 置 true，此时这些函数改为同步执行。

/** 写整型节点（如 Width/Height/Offset/包大小）。 */
int MultiCameraWindow::setIntNode(const char* node, int v)
{
    void* cam = activeHandle();
    if (!cam) return -1;
    if (m_syncWrite || !m_writer) return MV_CC_SetIntValueEx(cam, node, v);
    m_writer->intValue(cam, node, v);
    return MV_OK;
}

/** 写浮点节点（如 ExposureTime/Gain/Gamma）。 */
int MultiCameraWindow::setFloatNode(const char* node, float v)
{
    void* cam = activeHandle();
    if (!cam) return -1;
    if (m_syncWrite || !m_writer) return MV_CC_SetFloatValue(cam, node, v);
    m_writer->floatValue(cam, node, v);
    return MV_OK;
}

/** 写布尔节点（如 ReverseX/GammaEnable）。 */
int MultiCameraWindow::setBoolNode(const char* node, bool v)
{
    void* cam = activeHandle();
    if (!cam) return -1;
    if (m_syncWrite || !m_writer) return MV_CC_SetBoolValue(cam, node, v);
    m_writer->boolValue(cam, node, v);
    return MV_OK;
}

/** 按枚举数值写节点（如 TriggerMode/PixelFormat）。 */
int MultiCameraWindow::setEnumNode(const char* node, unsigned v)
{
    void* cam = activeHandle();
    if (!cam) return -1;
    if (m_syncWrite || !m_writer) return MV_CC_SetEnumValue(cam, node, v);
    m_writer->enumValue(cam, node, v);
    return MV_OK;
}

/** 按枚举字符串写节点，可读性更好，也不依赖具体数值。 */
int MultiCameraWindow::setEnumStr(const char* node, const char* s)
{
    void* cam = activeHandle();
    if (!cam) return -1;
    if (m_syncWrite || !m_writer) return MV_CC_SetEnumValueByString(cam, node, s);
    m_writer->enumString(cam, node, s);
    return MV_OK;
}

/** 执行命令型节点（如 TriggerSoftware/UserSetSave），执行一次生效一次。 */
int MultiCameraWindow::runCommand(const char* node)
{
    void* cam = activeHandle();
    if (!cam) return -1;
    if (m_syncWrite || !m_writer) return MV_CC_SetCommandValue(cam, node);
    m_writer->command(cam, node);
    return MV_OK;
}

/** 统一的错误提示：只在失败时把错误码写到状态栏，成功则保持原提示不变。 */
void MultiCameraWindow::report(int ret, const QString& what)
{
    if (ret != MV_OK)
        m_labelStatus->setText(QStringLiteral("%1失败: 0x%2")
            .arg(what).arg(static_cast<unsigned>(ret), 0, 16));
}
