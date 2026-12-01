#include "defectdetector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace defect {
namespace {

// 保证奇数且在 [lo, hi] 内
int makeOdd(int v, int lo, int hi)
{
    v = std::clamp(v, lo, hi);
    if (v % 2 == 0) {
        v = (v < hi) ? v + 1 : v - 1;
    }
    return v;
}

/**
 * 平场校正：用大尺度高斯模糊估计背景亮度分布，再做除法归一化。
 *
 * 关键：背景必须在缩小图上估计。
 * 如果直接在 5MP 原图上用 σ = 视野/8，OpenCV 会生成几千像素的高斯核，
 * 一帧要算几十秒（现场表现就是“图放进去了但一直没结果，鼠标还卡”）。
 * 这里先把图缩到最大边 320 像素估背景，再放大回原尺寸做除法，
 * 结果与大核高斯几乎等价，耗时从几十秒降到几毫秒。
 */
cv::Mat flatFieldCorrect(const cv::Mat& gray, double sigmaDiv, double target)
{
    constexpr int kBgWorkMax = 320;   // 背景估计用的最大边长
    const double maxDim = std::max(gray.cols, gray.rows);
    const double scale = std::min(1.0, kBgWorkMax / std::max(1.0, maxDim));

    cv::Mat small;
    if (scale < 1.0)
        cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_AREA);
    else
        small = gray;

    // σ 仍然按“视野/除数”的物理比例取，只是换算到缩小后的尺度
    const double sigma = std::max(1.0, std::max(small.cols, small.rows) / std::max(2.0, sigmaDiv));

    cv::Mat bgSmall;
    cv::GaussianBlur(small, bgSmall, cv::Size(0, 0), sigma);

    cv::Mat bg;
    cv::resize(bgSmall, bg, gray.size(), 0, 0, cv::INTER_LINEAR);

    cv::Mat g32, bg32, div;
    gray.convertTo(g32, CV_32F);
    bg.convertTo(bg32, CV_32F);

    // 背景亮的地方压低、暗的地方抬高，校正后背景趋近 target
    cv::divide(g32, bg32 + 1e-6f, div, target);

    cv::Mat out;
    div.convertTo(out, CV_8U);
    return out;
}

/**
 * 去高光：阈值找过曝区 -> 膨胀 -> inpaint 修补。
 * 高光区内部的缺陷是“信息缺失”，后续检测会把落在这里的候选标为“待复检”。
 */
cv::Mat removeHighlights(const cv::Mat& gray, const Params& p)
{
    cv::Mat hl;
    cv::threshold(gray, hl, p.highlightThresh, 255, cv::THRESH_BINARY);

    const int k = makeOdd(p.highlightDilate, 1, 31);
    if (k >= 3) {
        const cv::Mat se = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
        cv::dilate(hl, hl, se);
    }

    cv::Mat out = gray.clone();
    if (cv::countNonZero(hl) > 0) {
        cv::inpaint(gray, hl, out, std::max(0.5, p.inpaintRadius), cv::INPAINT_TELEA);
    }
    return out;
}

// 中位数 + MAD 稳健估计，mask 内像素才参与统计
void robustStats(const cv::Mat& residual, const cv::Mat& mask, double& median, double& sigma)
{
    median = 0.0;
    sigma = 0.0;
    if (residual.empty()) return;

    const cv::Mat src = residual.isContinuous() ? residual : residual.clone();
    const bool useMask = !mask.empty();
    const cv::Mat m = useMask ? (mask.isContinuous() ? mask : mask.clone()) : cv::Mat();

    std::vector<float> samples;
    const int total = static_cast<int>(src.total());
    const int step = std::max(1, total / 200000);
    samples.reserve(total / step + 1);

    const float* p = src.ptr<float>(0);
    const uchar* mp = useMask ? m.ptr<uchar>(0) : nullptr;
    for (int i = 0; i < total; i += step) {
        if (mp && mp[i] == 0) continue;
        samples.push_back(p[i]);
    }

    if (samples.size() < 64) {
        samples.clear();
        for (int i = 0; i < total; i += step) samples.push_back(p[i]);
    }
    if (samples.empty()) return;

    size_t mid = samples.size() / 2;
    std::nth_element(samples.begin(), samples.begin() + mid, samples.end());
    median = samples[mid];

    for (auto& v : samples) {
        v = std::abs(v - static_cast<float>(median));
    }
    mid = samples.size() / 2;
    std::nth_element(samples.begin(), samples.begin() + mid, samples.end());
    sigma = 1.4826 * samples[mid];
    sigma = std::max(sigma, 0.5);
}

// 最大连通域 + 填孔，得到完整的产品掩膜
cv::Mat largestComponent(const cv::Mat& binary)
{
    if (binary.empty()) return cv::Mat();

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);
    if (n <= 1) return cv::Mat();

    int best = -1;
    int bestArea = 0;
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area > bestArea) {
            bestArea = area;
            best = i;
        }
    }
    if (best < 0) return cv::Mat();

    const cv::Mat mask = (labels == best);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) return mask;

    cv::Mat filled = cv::Mat::zeros(mask.size(), CV_8U);
    cv::drawContours(filled, contours, -1, cv::Scalar(255), cv::FILLED);
    return filled;
}

// 连通域贴边比例：背景通常贴满四周，产品一般不会
double borderCoverage(const cv::Mat& mask)
{
    if (mask.empty()) return 1.0;

    const int w = mask.cols;
    const int h = mask.rows;
    int hit = 0;
    int total = 0;

    const int stepX = std::max(1, w / 100);
    for (int x = 0; x < w; x += stepX) {
        hit += (mask.at<uchar>(0, x) != 0) ? 1 : 0;
        hit += (mask.at<uchar>(h - 1, x) != 0) ? 1 : 0;
        total += 2;
    }
    const int stepY = std::max(1, h / 100);
    for (int y = 0; y < h; y += stepY) {
        hit += (mask.at<uchar>(y, 0) != 0) ? 1 : 0;
        hit += (mask.at<uchar>(y, w - 1) != 0) ? 1 : 0;
        total += 2;
    }
    return (total > 0) ? static_cast<double>(hit) / total : 1.0;
}

cv::Mat pickProduct(const cv::Mat& brightComp, const cv::Mat& darkComp, Polarity polarity)
{
    if (polarity == Polarity::Bright) return brightComp;
    if (polarity == Polarity::Dark) return darkComp;

    if (brightComp.empty()) return darkComp;
    if (darkComp.empty()) return brightComp;

    const double brightBorder = borderCoverage(brightComp);
    const double darkBorder = borderCoverage(darkComp);
    if (std::abs(brightBorder - darkBorder) > 0.05) {
        return (brightBorder < darkBorder) ? brightComp : darkComp;
    }
    return (cv::countNonZero(brightComp) <= cv::countNonZero(darkComp)) ? brightComp : darkComp;
}

cv::Mat segmentProductOtsu(const cv::Mat& gray, Polarity polarity, double offset)
{
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

    cv::Mat binarized;
    const double otsu =
        cv::threshold(blurred, binarized, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    const double thr = std::clamp(otsu + offset, 1.0, 254.0);

    cv::Mat bright, dark;
    cv::threshold(blurred, bright, thr, 255, cv::THRESH_BINARY);
    cv::threshold(blurred, dark, thr, 255, cv::THRESH_BINARY_INV);

    return pickProduct(largestComponent(bright), largestComponent(dark), polarity);
}

// 自适应阈值分割（局部邻域阈值，适合光照不均）
cv::Mat segmentProductAdaptive(const cv::Mat& gray, Polarity polarity, int blockSize, double c)
{
    const int block = makeOdd(blockSize, 3, 301);

    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

    cv::Mat bright;
    cv::adaptiveThreshold(blurred, bright, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                          cv::THRESH_BINARY, block, c);

    const cv::Mat se = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(bright, bright, cv::MORPH_CLOSE, se);

    cv::Mat dark;
    cv::bitwise_not(bright, dark);

    return pickProduct(largestComponent(bright), largestComponent(dark), polarity);
}

// 按 ROI 模式生成产品掩膜；返回空表示“全图”
cv::Mat productMask(const cv::Mat& gray, const Params& p)
{
    if (p.roi == RoiMode::Auto)
        return segmentProductOtsu(gray, p.polarity, p.segOffset);
    if (p.roi == RoiMode::Adaptive)
        return segmentProductAdaptive(gray, p.polarity, p.roiAdaptiveBlock, p.roiAdaptiveC);
    if (p.roi == RoiMode::Manual) {
        const cv::Rect rr = p.manualRoi & cv::Rect(0, 0, gray.cols, gray.rows);
        if (rr.width > 4 && rr.height > 4) {
            cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8U);
            mask(rr).setTo(255);
            return mask;
        }
    }
    return cv::Mat();
}

/**
 * Gabor 多方向增强（细划痕）。
 * 0°~165° 每 step 度一个核，取各方向 |响应| 的最大值。
 *
 * 性能：大图（>2048）先等比缩小再卷积，并把波长/核大小按同一比例缩小，
 * 这样既能保持“物理尺度”基本一致，又避免 12 个方向在 5MP 上算十几秒。
 */
cv::Mat gaborMaxResponse(const cv::Mat& work, const Params& p)
{
    constexpr int kGaborWorkMax = 2048;
    const double scale = std::min(1.0, kGaborWorkMax / static_cast<double>(
                                          std::max(work.cols, work.rows)));

    cv::Mat src;
    if (scale < 1.0) cv::resize(work, src, cv::Size(), scale, scale, cv::INTER_AREA);
    else src = work;

    cv::Mat f;
    src.convertTo(f, CV_32F);

    const int ksize = makeOdd(static_cast<int>(std::lround(p.gaborKernel * scale)), 3, 51);
    const double lambda = std::max(2.0, p.gaborLambda * scale);
    const double sigma = 0.56 * lambda;
    const double gamma = 0.5;
    const double psi = 0.0;
    const int step = std::clamp(p.gaborAngleStep, 5, 45);

    cv::Mat best;
    for (int angle = 0; angle < 180; angle += step) {
        const double theta = angle * CV_PI / 180.0;
        const cv::Mat kernel = cv::getGaborKernel(cv::Size(ksize, ksize), sigma, theta,
                                                  lambda, gamma, psi, CV_32F);
        cv::Mat resp;
        cv::filter2D(f, resp, CV_32F, kernel);
        cv::Mat absResp = cv::abs(resp);
        if (best.empty()) best = absResp;
        else cv::max(best, absResp, best);
    }
    if (best.empty()) return cv::Mat::zeros(work.size(), CV_32F);

    if (scale < 1.0) {
        cv::Mat full;
        cv::resize(best, full, work.size(), 0, 0, cv::INTER_LINEAR);
        return full;
    }
    return best;
}

// 缺陷增强：把不同缺陷类型转成同一张“响应图”（越亮越可疑）
cv::Mat enhance(const cv::Mat& work, const Params& p)
{
    cv::Mat residual;
    const int bgK = makeOdd(p.bgSize, 3, 301);

    switch (p.bg) {
        case BgMode::BlackHat: {
            // 黑帽：结构元取缺陷直径的 2~3 倍，专提“暗于背景的小块”，比 Top-Hat 稳
            cv::Mat blackhat;
            const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                                             cv::Size(bgK, bgK));
            cv::morphologyEx(work, blackhat, cv::MORPH_BLACKHAT, kernel);
            blackhat.convertTo(residual, CV_32F);
            break;
        }
        case BgMode::Dog: {
            cv::Mat workF, smallBlur, bigBlur;
            work.convertTo(workF, CV_32F);
            cv::GaussianBlur(workF, smallBlur, cv::Size(3, 3), 0);
            cv::GaussianBlur(workF, bigBlur, cv::Size(bgK, bgK), 0);
            cv::subtract(bigBlur, smallBlur, residual);
            break;
        }
        case BgMode::LocalMean: {
            cv::Mat workF, bgBlur;
            work.convertTo(workF, CV_32F);
            cv::blur(workF, bgBlur, cv::Size(bgK, bgK));
            cv::subtract(bgBlur, workF, residual);
            break;
        }
        case BgMode::Gabor: {
            residual = gaborMaxResponse(work, p);
            break;
        }
        case BgMode::Sobel: {
            // 磕碰/凹坑主要靠边缘和阴影：Scharr 梯度幅值
            cv::Mat f, gx, gy;
            work.convertTo(f, CV_32F);
            cv::Scharr(f, gx, CV_32F, 1, 0);
            cv::Scharr(f, gy, CV_32F, 0, 1);
            cv::magnitude(gx, gy, residual);
            break;
        }
    }

    if (residual.empty()) return cv::Mat::zeros(work.size(), CV_32F);
    return residual;
}

// 阈值分割（三种方式共用 minContrast 作为最小响应下限）
cv::Mat thresholdResidual(const cv::Mat& residual, const cv::Mat& maskRoi,
                          const Params& p, double& usedThreshold)
{
    cv::Mat maskBin;

    if (p.seg == SegMode::Robust) {
        double median = 0.0, sigma = 0.0;
        robustStats(residual, maskRoi, median, sigma);
        usedThreshold = std::max(p.minContrast, median + p.kSigma * sigma);
        maskBin = residual > usedThreshold;
    } else if (p.seg == SegMode::LocalSigma) {
        // 局部 μ + kσ：boxFilter 快速算均值与方差，适合背景亮度有缓变的图
        const int win = makeOdd(p.localWin, 3, 301);

        cv::Mat mean, meanSq, var;
        cv::boxFilter(residual, mean, CV_32F, cv::Size(win, win), cv::Point(-1, -1), false,
                      cv::BORDER_REPLICATE);
        cv::Mat sq;
        cv::multiply(residual, residual, sq);
        cv::boxFilter(sq, meanSq, CV_32F, cv::Size(win, win), cv::Point(-1, -1), false,
                      cv::BORDER_REPLICATE);
        cv::multiply(mean, mean, var);
        cv::subtract(meanSq, var, var);
        cv::threshold(var, var, 0.0, 0.0, cv::THRESH_TOZERO);   // 方差数值误差可能为负
        cv::sqrt(var, var);

        // 逐像素比较：残差 > 局部均值 + k*局部σ + 最小响应
        cv::Mat diff, thrMap;
        cv::subtract(residual, mean, diff);
        cv::multiply(var, p.localK, thrMap);
        cv::add(thrMap, cv::Scalar(p.minContrast), thrMap);
        maskBin = diff > thrMap;
        usedThreshold = p.minContrast;
    } else {
        // 自适应阈值：先把残差归一化到 8U，再做局部阈值
        double median = 0.0, sigma = 0.0;
        robustStats(residual, maskRoi, median, sigma);
        const double maxVal = std::max(1.0, median + 6.0 * sigma + p.minContrast);
        cv::Mat norm, norm8;
        residual.convertTo(norm, CV_32F, 255.0 / maxVal);
        norm.convertTo(norm8, CV_8U);

        const int block = makeOdd(p.segAdaptiveBlock, 3, 301);
        cv::Mat bin;
        cv::adaptiveThreshold(norm8, bin, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv::THRESH_BINARY, block, p.segAdaptiveC);

        cv::Mat binMask, contrastMask;
        cv::compare(bin, 0, binMask, cv::CMP_NE);
        cv::compare(residual, p.minContrast, contrastMask, cv::CMP_GE);
        cv::bitwise_and(binMask, contrastMask, maskBin);
        usedThreshold = p.minContrast;
    }

    if (!maskRoi.empty()) {
        cv::bitwise_and(maskBin, maskRoi, maskBin);
    }
    return maskBin;
}

void drawMarks(cv::Mat& bgr, const Result& r, cv::Scalar color)
{
    const double scale = std::max(bgr.cols, bgr.rows) / 1200.0;
    const int thickness = std::max(1, cvRound(2.0 * scale));
    const double fontScale = std::max(0.4, 0.6 * scale);

    for (size_t i = 0; i < r.defects.size(); ++i) {
        const Defect& d = r.defects[i];
        // 待复检的缺陷用橙色画，正常用传入颜色
        const cv::Scalar c = d.nearHighlight ? cv::Scalar(0, 165, 255) : color;
        cv::rectangle(bgr, d.box, c, thickness);

        const int arm = std::max(3, cvRound(6 * scale));
        const cv::Point pc(cvRound(d.center.x), cvRound(d.center.y));
        cv::line(bgr, cv::Point(pc.x - arm, pc.y), cv::Point(pc.x + arm, pc.y), c, 1);
        cv::line(bgr, cv::Point(pc.x, pc.y - arm), cv::Point(pc.x, pc.y + arm), c, 1);

        const std::string label = std::to_string(i + 1);
        cv::putText(bgr, label, cv::Point(d.box.x, std::max(12, d.box.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, c, thickness, cv::LINE_AA);
    }
}

cv::Mat toBgr(const cv::Mat& image)
{
    cv::Mat out;
    if (image.channels() == 1) {
        cv::cvtColor(image, out, cv::COLOR_GRAY2BGR);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, out, cv::COLOR_BGRA2BGR);
    } else {
        out = image.clone();
    }
    return out;
}

}  // namespace

Result detect(const cv::Mat& image, const Params& p)
{
    const auto t0 = std::chrono::steady_clock::now();

    Result r;
    if (image.empty()) return r;

    // ---------- 1. 转灰度 ----------
    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = image.clone();
    }

    // ---------- 2. 平场校正（去除亮度梯度）----------
    if (p.flatField) {
        gray = flatFieldCorrect(gray, p.ffSigmaDiv, p.ffTarget);
    }

    // ---------- 3. 去高光（记录掩膜，内部缺陷标待复检）----------
    if (p.removeHighlight) {
        cv::Mat hl;
        cv::threshold(gray, hl, p.highlightThresh, 255, cv::THRESH_BINARY);
        const int k = makeOdd(p.highlightDilate, 1, 31);
        if (k >= 3) {
            const cv::Mat se = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
            cv::dilate(hl, hl, se);
        }
        r.highlightMask = hl;
        r.highlightPixels = cv::countNonZero(hl);
        if (r.highlightPixels > 0) {
            gray = removeHighlights(gray, p);
        }
    }

    // ---------- 4. 保边去噪（小核，避免把缺陷抹掉）----------
    if (p.denoise == DenoiseMode::Bilateral) {
        const int k = makeOdd(p.denoiseKernel, 1, 31);
        if (k >= 3) {
            // 注意：bilateralFilter 不允许原地处理（src.data != dst.data 是硬性断言），
            // 必须输出到临时 Mat 再替换，否则会抛 cv::Exception 导致后台任务崩溃。
            cv::Mat filtered;
            cv::bilateralFilter(gray, filtered, k, p.denoiseSigmaColor,
                                p.denoiseSigmaSpace, cv::BORDER_REPLICATE);
            gray = filtered;
        }
    } else if (p.denoise == DenoiseMode::Median) {
        const int k = makeOdd(p.denoiseKernel, 1, 31);
        if (k >= 3) {
            cv::Mat filtered;
            cv::medianBlur(gray, filtered, k);
            gray = filtered;
        }
    }

    // ---------- 5. 局部对比度增强 ----------
    if (p.clahe) {
        const int tile = std::clamp(p.claheTile, 2, 32);
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(std::max(0.1, p.claheClip),
                                                   cv::Size(tile, tile));
        cv::Mat enhanced;
        clahe->apply(gray, enhanced);
        gray = enhanced;
    }

    r.gray = gray;

    // ---------- 6. 产品分割 (ROI) ----------
    cv::Mat roiMask = productMask(gray, p);
    cv::Rect roiBox;
    bool roiActive = false;

    if (!roiMask.empty()) {
        const cv::Rect box = cv::boundingRect(roiMask);
        const int area = cv::countNonZero(roiMask);
        if (box.width > 8 && box.height > 8 &&
            area < static_cast<int>(gray.total() * 0.98)) {
            roiBox = box;
            roiActive = true;
        }
    }

    const cv::Rect workBox = roiActive ? roiBox : cv::Rect(0, 0, gray.cols, gray.rows);
    const cv::Mat grayRoi = gray(workBox);
    const cv::Mat maskRoi = roiActive ? cv::Mat(roiMask(workBox)) : cv::Mat();

    // ---------- 7. 缺陷增强 ----------
    cv::Mat residual = enhance(grayRoi, p);
    cv::threshold(residual, residual, 0.0, 0.0, cv::THRESH_TOZERO);
    if (!maskRoi.empty()) {
        cv::bitwise_and(residual, residual, residual, maskRoi);
    }

    // ---------- 8. 阈值分割 ----------
    double usedThreshold = p.minContrast;
    cv::Mat maskBin = thresholdResidual(residual, maskRoi, p, usedThreshold);
    r.threshold = usedThreshold;

    // ---------- 9. 特征筛选与分类 ----------
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(maskBin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const int maxArea = (p.maxArea > 0) ? p.maxArea : std::numeric_limits<int>::max();
    const double minAspect = std::max(1.0, p.minAspect);
    const double maxAspect = std::max(minAspect, p.maxAspect);

    for (const auto& c : contours) {
        const double area = cv::contourArea(c);
        if (area < p.minArea || area > maxArea) continue;

        Defect d;
        d.area = area;
        d.box = cv::boundingRect(c);
        if (d.box.width < 1 || d.box.height < 1) continue;

        // 长宽比（长短轴近似）与圆度（4πA/P²）
        d.aspect = static_cast<double>(std::max(d.box.width, d.box.height)) /
                   std::max(1, std::min(d.box.width, d.box.height));
        const double peri = cv::arcLength(c, true);
        d.circularity = (peri > 1e-6) ? (4.0 * CV_PI * area) / (peri * peri) : 0.0;

        if (d.aspect < minAspect || d.aspect > maxAspect) continue;
        if (d.circularity < p.minCircularity) continue;

        double resMin = 0.0, resMax = 0.0;
        cv::minMaxLoc(residual(d.box), &resMin, &resMax);
        d.contrast = resMax;
        if (d.contrast < p.minContrast) continue;

        d.meanGray = cv::mean(grayRoi(d.box))[0];

        // 落在高光修补区的缺陷：信息缺失，标“待复检”
        if (!r.highlightMask.empty()) {
            const cv::Rect hb = d.box & cv::Rect(0, 0, r.highlightMask.cols,
                                                 r.highlightMask.rows);
            if (hb.width > 0 && hb.height > 0 &&
                cv::countNonZero(r.highlightMask(hb)) > 0) {
                d.nearHighlight = true;
            }
        }

        // 简单形态分类：长条 -> 划痕；圆 -> 黑点；其余 -> 凹坑/磕碰
        if (d.aspect >= p.scratchAspect) {
            d.kind = DefectKind::Scratch;
        } else if (d.circularity >= p.spotCircularity) {
            d.kind = DefectKind::Spot;
        } else {
            d.kind = DefectKind::Dent;
        }

        const cv::Moments m = cv::moments(c);
        cv::Point2f center;
        if (m.m00 > 0) {
            center = cv::Point2f(static_cast<float>(m.m10 / m.m00),
                                 static_cast<float>(m.m01 / m.m00));
        } else {
            center = cv::Point2f(d.box.x + d.box.width / 2.0f,
                                 d.box.y + d.box.height / 2.0f);
        }

        d.box.x += workBox.x;
        d.box.y += workBox.y;
        d.center = cv::Point2f(center.x + workBox.x, center.y + workBox.y);

        r.defects.push_back(d);
    }

    std::sort(r.defects.begin(), r.defects.end(),
              [](const Defect& a, const Defect& b) { return a.area > b.area; });

    // ---------- 10. 输出全图尺寸的中间结果 ----------
    r.residual = cv::Mat::zeros(gray.size(), CV_32F);
    residual.copyTo(r.residual(workBox));
    r.mask = cv::Mat::zeros(gray.size(), CV_8U);
    maskBin.copyTo(r.mask(workBox));

    if (roiActive) {
        r.roiMask = cv::Mat::zeros(gray.size(), CV_8U);
        roiMask.copyTo(r.roiMask);
        r.roiBox = roiBox;
        r.roiActive = true;
    }

    const auto t1 = std::chrono::steady_clock::now();
    r.elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

cv::Mat segmentOnly(const cv::Mat& image, const Params& p)
{
    if (image.empty()) return cv::Mat();

    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = image.clone();
    }

    if (p.flatField) gray = flatFieldCorrect(gray, p.ffSigmaDiv, p.ffTarget);
    return productMask(gray, p);
}

cv::Mat renderOverlay(const cv::Mat& image, const Result& r)
{
    cv::Mat out = toBgr(image);
    drawMarks(out, r, cv::Scalar(0, 255, 0));
    return out;
}

cv::Mat renderResidual(const Result& r)
{
    if (r.residual.empty()) return cv::Mat();

    const double maxVal = std::max(r.threshold * 2.0, 1.0);
    cv::Mat scaled;
    r.residual.convertTo(scaled, CV_8U, 255.0 / maxVal);

    cv::Mat heat;
    cv::applyColorMap(scaled, heat, cv::COLORMAP_JET);

    cv::Mat grayBgr;
    cv::cvtColor(r.gray, grayBgr, cv::COLOR_GRAY2BGR);
    cv::Mat out;
    cv::addWeighted(grayBgr, 0.45, heat, 0.55, 0.0, out);

    if (r.roiActive && !r.roiMask.empty()) {
        cv::Mat outside;
        cv::bitwise_not(r.roiMask, outside);
        grayBgr.copyTo(out, outside);
    }

    drawMarks(out, r, cv::Scalar(0, 255, 0));
    return out;
}

cv::Mat renderMask(const Result& r)
{
    if (r.mask.empty()) return cv::Mat();
    cv::Mat out;
    cv::cvtColor(r.mask, out, cv::COLOR_GRAY2BGR);
    drawMarks(out, r, cv::Scalar(0, 255, 0));
    return out;
}

cv::Mat renderRoi(const cv::Mat& image, const Result& r)
{
    cv::Mat out = toBgr(image);
    if (!r.roiActive || r.roiMask.empty()) return out;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(r.roiMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double scale = std::max(out.cols, out.rows) / 1200.0;
    const int thickness = std::max(1, cvRound(2.0 * scale));
    cv::drawContours(out, contours, -1, cv::Scalar(255, 255, 0), thickness, cv::LINE_AA);
    return out;
}

cv::Mat renderHighlight(const Result& r)
{
    if (r.highlightMask.empty()) return cv::Mat();
    cv::Mat out;
    cv::cvtColor(r.highlightMask, out, cv::COLOR_GRAY2BGR);
    drawMarks(out, r, cv::Scalar(0, 255, 0));
    return out;
}

}  // namespace defect
