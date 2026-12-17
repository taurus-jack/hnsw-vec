# 构建阶段
FROM gcc:14 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build -j"$(nproc)"

# 运行阶段：复用 gcc:14 镜像以保证 libstdc++/glibc ABI 一致，避免 libc 版本问题
FROM gcc:14
COPY --from=build /app/build/server /usr/local/bin/hnsw-server
COPY --from=build /app/build/bench_client /usr/local/bin/hnsw-bench
EXPOSE 8080
CMD ["hnsw-server", "--port", "8080"]
