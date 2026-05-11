# PrivacyCam

PrivacyCam is a C++ and OpenCV-based video privacy tool that detects faces in a video, keeps the main face visible, and automatically blurs smaller faces such as profile icons, chat avatars, or background faces.

The project was built as a computer vision and performance-focused portfolio project. It uses OpenCV's YuNet face detector, frame caching, and benchmark measurements to balance small-face detection accuracy with runtime performance.

## Features

- Processes a local input video from `data/input.mp4`
- Uses OpenCV YuNet face detection with an ONNX model
- Keeps the largest detected face clear as the main face
- Blurs smaller detected faces for privacy protection
- Saves the processed video to `output/blurred_output.mp4`
- Displays a resized preview window for easier viewing
- Reuses cached face detections every few frames for better speed
- Measures average FPS, frame time, raw face count, blurred face count, and YuNet detection time

## Project Goal

The goal of this project is to explore privacy-focused video processing using C++ and OpenCV.

Unlike a basic face blur tool that blurs every detected face, PrivacyCam keeps the main speaker's face visible while anonymizing smaller faces in the scene. This is useful for videos that contain UI overlays, profile icons, chat avatars, livestream comments, or background participants.

## How It Works

PrivacyCam follows this processing pipeline:

```text
Input video
→ Resize frame for faster face detection
→ Run YuNet face detection
→ Convert detection boxes back to original frame coordinates
→ Select the largest detected face as the main face
→ Keep the main face clear
→ Blur all smaller detected faces
→ Save processed frame to output video
→ Display preview with performance status
```

## Technology Used

- C++
- OpenCV
- YuNet face detection model
- CMake
- vcpkg
- Visual Studio C++ toolchain

## Folder Structure

```text
PrivacyCam/
    src/
        main.cpp
    
    data/
        face_detection_yunet_2023mar.onnx
        input.mp4       # Not included in GitHub repo

    output/
        blurred_output.mp4      # Generated output, not included in GitHub repo

    CMakeLists.txt
    README.md
    .gitignore
```

## Required Files

This project requires the YuNet ONNX model:

`data/face_detection_yunet_2023mar.onnx`

Sample input and output videos are not included in the repository for privacy reasons.

To run the project, place an input video here:

`data/input.mp4`

The processed video will be saved here:

`output/blurred_output.mp4`

## Build Instructions

This project was built on Windows using CMake, vcpkg, OpenCV, and the Visual Studio C++ toolchain.

From the project root:

```powershell
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/Users/acos2/vcpkg/scripts/buildsystems/vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows

cmake --build build --config Release
```

If cmake is not available in PowerShell, the Visual Studio CMake executable can be used directly:

```powershell
& "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

## Run Instructions

After building the project, run:

```powershell
.\build\Release\PrivacyCam.exe
```

The app will:

```text
1. Open data/input.mp4
2. Detect faces using YuNet
3. Keep the largest face clear
4. Blur smaller detected faces
5. Save the result to output/blurred_output.mp4
6. Print a performance summary in the terminal
```

## Default Settings

The final default settings were selected based on benchmark results.

```cpp
int detectionWidth = 960;       // Balanced setting based on benchmark results
int detectEveryNFrames = 3;     // Reuses detections to improve runtime performance
```

## Performance Results

The benchmark compares different detection widths while keeping `detectEveryNFrames = 3`.

| Detection Width | Detect Every N Frames | Avg FPS | Avg Frame Time | Avg Raw Faces | Avg Blurred Faces | Avg YuNet Detection Time |
| --------------: | --------------------: | ------: | -------------: | ------------: | ----------------: | -----------------------: |
|             720 |                     3 |   44.03 |       22.71 ms |          2.50 |              1.50 |                 59.80 ms |
|             960 |                     3 |   27.42 |       36.47 ms |          4.62 |              3.62 |                100.53 ms |
|            1080 |                     3 |   23.61 |       42.35 ms |          4.19 |              3.19 |                118.09 ms |

## Performance Analysis

The benchmark shows a clear trade-off between speed and small-face coverage.

A detection width of 720 achieved the highest FPS at 44.03, but it detected and blurred fewer small faces. A detection width of 1080 increased the detection resolution but reduced the average FPS to 23.61.

The 960 setting provided the best overall balance. It processed the video at 27.42 FPS while blurring an average of 3.62 smaller faces per frame, which was the highest small-face blur coverage in the benchmark.

Based on these results, 960 was selected as the default detection width.

## Optimization Strategy

Running YuNet detection on every frame was slower, especially at higher detection resolutions. To improve runtime performance, PrivacyCam runs face detection every few frames and reuses cached face boxes between detection frames.

```text
- Frame 0: Run YuNet detection
- Frame 1: Reuse cached face boxes
- Frame 2: Reuse cached face boxes
- Frame 3: Run YuNet detection again
```

This approach improves speed while keeping detection results stable enough for this use case.

## Example Output

The program prints a performance summary after processing the video.

```text
Output saved to: output/blurred_output.mp4

Performance Summary
-------------------
Detection width: 960
Detect every N frames: 3
Processed frames: 334
Average FPS: 27.42
Average frame time: 36.47 ms
Average raw faces per frame: 4.62
Average blurred faces per frame: 3.62
Average YuNet detection time: 100.53 ms
Actual detection runs: 112
```

## What I Learned

Through this project, I practiced:

- Building a C++ computer vision project with OpenCV
- Using a DNN-based face detector through YuNet
- Processing video frame by frame
- Applying region-based blur to selected face boxes
- Balancing accuracy and runtime performance
- Measuring FPS, frame time, and detection time
- Using caching to reduce repeated detection work
- Creating benchmark results for a performance-focused portfolio project

## Future Improvements

Potential future improvements include:

- Add command-line arguments for input path, output path, detection width, and detection frequency
- Add a preview mode and export mode
- Add a GUI for selecting input videos
- Add GPU-accelerated blur processing
- Add more robust tracking between detection frames
- Export benchmark results to CSV
- Compare CPU blur and GPU blur performance
- Add person detection for street scenes where faces are too small, distant, or not visible
- Explore YOLO-based pedestrian detection for stronger anonymization when face detection is not reliable

## Privacy Note

Input and output videos are excluded from this repository to avoid uploading personal or private video data.

## Author

Built by Olivia Choi as a C++ / OpenCV computer vision portfolio project.