cmake_minimum_required(VERSION 3.16)
project(PrivacyCam)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(PrivacyCam
    src/main.cpp
)

target_link_libraries(PrivacyCam
    ${OpenCV_LIBS}
)