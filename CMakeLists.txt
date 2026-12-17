cmake_minimum_required(VERSION 3.15)
project(hnsw_vec CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/O2 /utf-8)
else()
  add_compile_options(-O3)
endif()

find_package(Threads REQUIRED)

add_library(hnsw STATIC
  src/dist.cpp
  src/bruteforce.cpp
  src/index.cpp
)
target_include_directories(hnsw PUBLIC include third_party)

# demo：本地基准（recall@k vs efSearch 权衡）
add_executable(demo src/main.cpp)
target_link_libraries(demo PRIVATE hnsw)

# server：HTTP 服务
add_executable(server src/server.cpp)
target_link_libraries(server PRIVATE hnsw Threads::Threads)
if(WIN32)
  target_link_libraries(server PRIVATE ws2_32 crypt32)
endif()

# bench_client：HTTP 压测客户端（仅依赖 httplib，不打本地索引）
add_executable(bench_client src/bench_client.cpp)
target_include_directories(bench_client PRIVATE third_party)
target_link_libraries(bench_client PRIVATE Threads::Threads)
if(WIN32)
  target_link_libraries(bench_client PRIVATE ws2_32 crypt32)
endif()
