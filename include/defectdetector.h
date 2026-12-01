#ifndef DEFECTDETECTOR_H
#define DEFECTDETECTOR_H

#include <opencv2/opencv.hpp>
#include <vector>

// 传统图像算法：平场校正 -> 去高光 -> 保边去噪 -> CLAHE -> 产品分割
//               -> 缺陷增强（黑帽/DOG/局部均值/Gabor/Sobel）-> 阈值分割
//               -> 特征筛选与分类 -> 输出标注结果。
// 所有阈值都是参数，界面可实时调整，不写死。
namespace defect {

enum class BlurMode
{
    Gaussian = 0,   // 高斯滤波（保留兼容，界面已改用 DenoiseMode）
    Bilateral = 1,
    None = 2
};

// 缺陷增强算子
enum class BgMode
{
    BlackHat = 0,   // 黑帽：暗于背景的小块（黑点首选）
    Dog = 1,        // 高斯差分
    LocalMean = 2,  // 局部均值背景
    Gabor = 3,      // Gabor 多方向（细划痕）
    Sobel = 4       // Sobel/Scharr 梯度幅值（磕碰、凹坑边缘）
};

// 产品区域（ROI）分割方式
enum class RoiMode
{
    Auto = 0,      // Otsu + 最大连通域
    Manual = 1,    // 手动框选
    Full = 2,      // 全图
    Adaptive = 3   // 自适应阈值分割（光照不均）
};

enum class Polarity
{
    Bright = 0,
    Dark = 1,
    Auto = 2
};

// 保边去噪方式
enum class DenoiseMode
{
    Bilateral = 0,  // 双边滤波（保边、抑纹理）
    Median = 1,     // 中值滤波（3x3 去椒盐，小缺陷不糊）
    None = 2
};

// 缺陷阈值分割方式
enum class SegMode
{
    Robust = 0,      // 全局稳健阈值：中位数 + k * MAD
    LocalSigma = 1,  // 局部 μ + kσ（boxFilter 快速算均值方差）
    Adaptive = 2     // 归一化后 adaptiveThreshold
};

// 缺陷类别（按形态特征粗分类，供后续规则/分类器使用）
enum class DefectKind
{
    Spot = 0,     // 黑点
    Scratch = 1,  // 划痕
    Dent = 2      // 磕碰/凹坑（边缘型）
};

struct Params
{
    // ---------- 1. 平场校正 ----------
    bool flatField = true;
    double ffSigmaDiv = 8.0;     // σ = 视野最大边 / 该值（约 8 倍）
    double ffTarget = 128.0;     // 校正后的背景目标灰度

    // ---------- 2. 高光去除 ----------
    bool removeHighlight = true;
    int highlightThresh = 245;   // 高光判定灰度
    int highlightDilate = 5;     // 高光掩膜膨胀核（奇数）
    double inpaintRadius = 3.0;  // 修补半径

    // ---------- 3. 保边去噪 ----------
    DenoiseMode denoise = DenoiseMode::Bilateral;
    int denoiseKernel = 5;
    double denoiseSigmaColor = 30.0;
    double denoiseSigmaSpace = 30.0;

    // ---------- 4. 局部对比度增强 ----------
    // 实拍图纹理较强时 CLAHE 会把噪声一起放大（实测同一张笔筒照片：开=1600+ 误检，关=30 左右），
    // 因此默认关闭，需要时再勾选。
    bool clahe = false;
    double claheClip = 2.5;
    int claheTile = 8;

    // ---------- 5. 产品分割 (ROI) ----------
    RoiMode roi = RoiMode::Auto;
    Polarity polarity = Polarity::Auto;
    double segOffset = 0.0;
    cv::Rect manualRoi;
    int roiAdaptiveBlock = 51;   // ROI 自适应窗口
    double roiAdaptiveC = 10.0;  // ROI 自适应常数

    // ---------- 6. 缺陷增强 ----------
    BgMode bg = BgMode::BlackHat;
    int bgSize = 15;             // 黑帽结构元 / 背景窗口（建议取缺陷直径 2~3 倍）
    double gaborLambda = 8.0;    // Gabor 波长
    int gaborKernel = 15;        // Gabor 核大小
    int gaborAngleStep = 15;     // 方向步进（度）

    // ---------- 7. 阈值分割 ----------
    SegMode seg = SegMode::Robust;
    double kSigma = 4.0;         // Robust: 中位数 + k*σ
    int localWin = 31;           // LocalSigma: 局部窗口（奇数）
    double localK = 3.5;         // LocalSigma: μ + kσ
    int segAdaptiveBlock = 51;   // Adaptive: 窗口（奇数）
    double segAdaptiveC = 8.0;   // Adaptive: C
    double minContrast = 15.0;   // 最小响应（各方式的公共下限）

    // ---------- 8. 特征筛选 ----------
    int minArea = 10;
    int maxArea = 20000;
    double minAspect = 1.0;      // 长宽比下限
    double maxAspect = 1000.0;   // 长宽比上限
    double minCircularity = 0.0; // 圆度下限（0~1）

    // ---------- 9. 判定规则 ----------
    double scratchAspect = 3.0;  // 长宽比 >= 该值判为划痕
    double spotCircularity = 0.6; // 圆度 >= 该值判为黑点，否则算凹坑/磕碰
};

struct Defect
{
    cv::Rect box;
    cv::Point2f center;
    double area = 0;
    double contrast = 0;   // 与背景的最大差异（残差峰值）
    double meanGray = 0;
    double aspect = 1.0;   // 长宽比 max/min
    double circularity = 0; // 4πA/P²
    DefectKind kind = DefectKind::Spot;
    bool nearHighlight = false;  // 位于高光修补区（信息缺失，需复检）
};

struct Result
{
    cv::Mat gray;                  // 校正后的灰度图 (CV_8U)
    cv::Mat residual;              // 残差/响应图 (CV_32F)
    cv::Mat mask;                  // 缺陷二值掩膜 (CV_8U)
    cv::Mat roiMask;               // 产品区域掩膜
    cv::Mat highlightMask;         // 高光区域掩膜（待复检）
    cv::Rect roiBox;
    bool roiActive = false;
    int highlightPixels = 0;       // 高光像素数
    std::vector<Defect> defects;
    double threshold = 0.0;        // 实际使用的全局阈值（LocalSigma/Adaptive 时是下限）
    double elapsedMs = 0.0;
};

Result detect(const cv::Mat& image, const Params& p);

// 只做“预处理 + 产品分割”，返回产品掩膜（调分割参数时用）
cv::Mat segmentOnly(const cv::Mat& image, const Params& p);

cv::Mat renderOverlay(const cv::Mat& image, const Result& r);
cv::Mat renderResidual(const Result& r);
cv::Mat renderMask(const Result& r);
cv::Mat renderRoi(const cv::Mat& image, const Result& r);
cv::Mat renderHighlight(const Result& r);

}  // namespace defect

#endif  // DEFECTDETECTOR_H
