#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <chrono>
#include <iomanip>

cv::Rect clampRectToFrame(const cv::Rect& rect, const cv::Size& frameSize) {
    cv::Rect frameBounds(0, 0, frameSize.width, frameSize.height);
    return rect & frameBounds;
}

void blurFace(cv::Mat& frame, const cv::Rect& faceBox) {
    // Add small padding so the blur covers the face naturally.
    int paddingX = static_cast<int>(faceBox.width * 0.03);
    int paddingY = static_cast<int>(faceBox.height * 0.05);

    cv::Rect paddedBox(
        faceBox.x - paddingX,
        faceBox.y - paddingY,
        faceBox.width + paddingX * 2,
        faceBox.height + paddingY * 2
    );

    cv::Rect safeBox = clampRectToFrame(paddedBox, frame.size());

    if (safeBox.width <= 0 || safeBox.height <= 0) {
        return;
    }

    cv::Mat faceRegion = frame(safeBox);

    // Kernel size must be odd. Larger number = stronger blur.
    int blurSize = 75;

    cv::GaussianBlur(
        faceRegion,
        faceRegion,
        cv::Size(blurSize, blurSize),
        0
    );
}

int main() {
    std::string inputPath = "data/input.mp4";
    std::string outputPath = "output/blurred_output.mp4";
    std::string modelPath = "data/face_detection_yunet_2023mar.onnx";

    cv::VideoCapture video(inputPath);

    if (!video.isOpened()) {
        std::cerr << "Error: Could not open video file: " << inputPath << std::endl;
        return 1;
    }

    cv::Mat firstFrame;
    video >> firstFrame;

    if (firstFrame.empty()) {
        std::cerr << "Error: Could not read first frame from video." << std::endl;
        return 1;
    }

    double scoreThreshold = 0.55;
    double nmsThreshold = 0.3;
    int topK = 5000;

    cv::Ptr<cv::FaceDetectorYN> faceDetector = cv::FaceDetectorYN::create(
        modelPath,
        "",
        firstFrame.size(),
        scoreThreshold,
        nmsThreshold,
        topK
    );

    if (faceDetector == nullptr) {
        std::cerr << "Error: Could not create YuNet face detector." << std::endl;
        return 1;
    }

    video.set(cv::CAP_PROP_POS_FRAMES, 0);

    double videoFps = video.get(cv::CAP_PROP_FPS);
    if (videoFps <= 0) {
        videoFps = 30;
    }

    std::filesystem::create_directories("output");

    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');

    cv::VideoWriter outputVideo(
        outputPath,
        fourcc,
        videoFps,
        firstFrame.size()
    );

    if (!outputVideo.isOpened()) {
        std::cerr << "Error: Could not create output video file: " << outputPath << std::endl;
        return 1;
    }

    std::cout << "Video opened successfully: " << inputPath << std::endl;
    std::cout << "YuNet model loaded successfully: " << modelPath << std::endl;

    cv::Mat frame;

    int frameIndex = 0;
    int detectionWidth = 960;       // Higher value improves small-face detection accuracy
    int detectEveryNFrames = 3;      // Run face detection every 3 frames

    std::vector<cv::Rect> cachedFaceBoxes;
    int cachedRawFaceCount = 0;

    int processedFrameCount = 0;
    int actualDetectionCount = 0;

    double totalFrameTimeMs = 0.0;
    double totalDetectionTimeMs = 0.0;

    long long totalRawFaceCount = 0;
    long long totalBlurredFaceCount = 0;

    while (true) {
        video >> frame;

        if (frame.empty()) {
            break;
        }

        auto frameStart = std::chrono::high_resolution_clock::now();

        std::vector<cv::Rect> faceBoxes;
        int rawFaceCount = 0;

        bool shouldDetect = frameIndex % detectEveryNFrames == 0 || cachedFaceBoxes.empty();

        if (shouldDetect) {
            // Run face detection on a smaller frame for better speed.
            cv::Mat detectionFrame;

            int safeDetectionWidth = std::min(detectionWidth, frame.cols);
            double detectionScale = static_cast<double>(safeDetectionWidth) / frame.cols;
            int detectionHeight = static_cast<int>(frame.rows * detectionScale);

            cv::resize(frame, detectionFrame, cv::Size(safeDetectionWidth, detectionHeight));

            faceDetector->setInputSize(detectionFrame.size());

            auto detectionStart = std::chrono::high_resolution_clock::now();

            cv::Mat faces;
            faceDetector->detect(detectionFrame, faces);

            auto detectionEnd = std::chrono::high_resolution_clock::now();

            double detectionTimeMs =
                std::chrono::duration<double, std::milli>(detectionEnd - detectionStart).count();
            
            totalDetectionTimeMs += detectionTimeMs;
            actualDetectionCount++;

            // Scale detection coordinates back to the original frame.
            double scaleX = static_cast<double>(frame.cols) / detectionFrame.cols;
            double scaleY = static_cast<double>(frame.rows) / detectionFrame.rows;

            rawFaceCount = faces.empty() ? 0 : faces.rows;

            if (!faces.empty()) {
                for (int i = 0; i < faces.rows; i++) {
                    float x = faces.at<float>(i, 0) * scaleX;
                    float y = faces.at<float>(i, 1) * scaleY;
                    float w = faces.at<float>(i, 2) * scaleX;
                    float h = faces.at<float>(i, 3) * scaleY;
                    float score = faces.at<float>(i, 14);

                    // Ignore weak detections.
                    if (score < 0.55f) {
                        continue;
                    }

                    cv::Rect faceBox(
                        static_cast<int>(x),
                        static_cast<int>(y),
                        static_cast<int>(w),
                        static_cast<int>(h)
                    );

                    faceBox = clampRectToFrame(faceBox, frame.size());

                    if (faceBox.width <= 0 || faceBox.height <= 0) {
                        continue;
                    }

                    faceBoxes.push_back(faceBox);
                }
            }

            cachedFaceBoxes = faceBoxes;
            cachedRawFaceCount = rawFaceCount;
        }
        else {
            // Reuse previous detection results to avoid running YuNet every frame.
            faceBoxes = cachedFaceBoxes;
            rawFaceCount = cachedRawFaceCount;
        }

        int mainFaceCount = 0;
        int blurredFaceCount = 0;
        int mainFaceIndex = -1;

        // Track the largest face as the main face.
        for (int i = 0; i < static_cast<int>(faceBoxes.size()); i++) {
            if (mainFaceIndex == -1 ||
                faceBoxes[i].area() > faceBoxes[mainFaceIndex].area()) {
                mainFaceIndex = i;
            }
        }

        // Main face stays clear. Smaller detected faces get blurred.
        for (int i = 0; i < static_cast<int>(faceBoxes.size()); i++) {
            if (i == mainFaceIndex) {
                mainFaceCount = 1;
                continue;
            }

            blurFace(frame, faceBoxes[i]);
            blurredFaceCount++;
        }

        totalRawFaceCount += rawFaceCount;
        totalBlurredFaceCount += blurredFaceCount;

        // Save the processed frame without the preview status text.
        outputVideo.write(frame);

        auto frameEnd = std::chrono::high_resolution_clock::now();

        double frameTimeMs =
            std::chrono::duration<double, std::milli>(frameEnd - frameStart).count();
        
        totalFrameTimeMs += frameTimeMs;
        processedFrameCount++;

        double currentFps = frameTimeMs > 0.0 ? 1000.0 / frameTimeMs : 0.0;

        std::string status = "Main: " + std::to_string(mainFaceCount) +
                             " / Blurred: " + std::to_string(blurredFaceCount) +
                             " / Raw: " + std::to_string(rawFaceCount) +
                             " / FPS: " + std::to_string(static_cast<int>(currentFps));

        cv::putText(
            frame,
            status,
            cv::Point(30, 40),
            cv::FONT_HERSHEY_SIMPLEX,
            1.0,
            cv::Scalar(0, 255, 0),
            2
        );

        // Resize only for display so the preview fits on the screen.
        cv::Mat displayFrame;

        int targetWidth = 720;      // Resizes the preview window for display only
        double scale = static_cast<double>(targetWidth) / frame.cols;
        int targetHeight = static_cast<int>(frame.rows * scale);

        cv::resize(frame, displayFrame, cv::Size(targetWidth, targetHeight));

        cv::imshow("PrivacyCam YuNet Face Detection Test", displayFrame);

        frameIndex++;

        char key = static_cast<char>(cv::waitKey(1));
        if (key == 'q' || key == 'Q') {
            break;
        }
    }

    video.release();
    outputVideo.release();
    cv::destroyAllWindows();

    std::cout << "Output saved to: " << outputPath << std::endl;

    if (processedFrameCount > 0) {
        double averageFrameTimeMs = totalFrameTimeMs / processedFrameCount;
        double averageFps = 1000.0 / averageFrameTimeMs;

        double averageRawFaces =
            static_cast<double>(totalRawFaceCount) / processedFrameCount;

        double averageBlurredFaces =
            static_cast<double>(totalBlurredFaceCount) / processedFrameCount;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "\nPerformance Summary" << std::endl;
        std::cout << "-------------------" << std::endl;
        std::cout << "Detection width: " << detectionWidth << std::endl;
        std::cout << "Detect every N frames: " << detectEveryNFrames << std::endl;
        std::cout << "Processed frames: " << processedFrameCount << std::endl;
        std::cout << "Average FPS: " << averageFps << std::endl;
        std::cout << "Average frame time: " << averageFrameTimeMs << " ms" << std::endl;
        std::cout << "Average raw faces per frame: " << averageRawFaces << std::endl;
        std::cout << "Average blurred faces per frame: " << averageBlurredFaces << std::endl;

        if (actualDetectionCount > 0) {
            double averageDetectionTimeMs = totalDetectionTimeMs / actualDetectionCount;
            std::cout << "Average YuNet detection time: "
                      << averageDetectionTimeMs << " ms" << std::endl;
            std::cout << "Actual detection runs: " << actualDetectionCount << std::endl;
        }
    }

    return 0;
}