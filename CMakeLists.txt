cmake_minimum_required(VERSION 3.15)
project(hnsw_vec CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  # /utf-8: 让 MSVC 按 UTF-8 读源码，避免中文注释在 GBK 代码页下解析错乱
  add_compile_options(/O2 /utf-8)
else()
  add_compile_options(-O3)
endif()

add_library(hnsw STATIC
  src/dist.cpp
  src/bruteforce.cpp
  src/index.cpp
)
target_include_directories(hnsw PUBLIC include)

add_executable(demo src/main.cpp)
target_link_libraries(demo PRIVATE hnsw)
