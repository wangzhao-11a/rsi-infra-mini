"""服务就绪后丢掉模型权重文件的页缓存。

权重已经拷进 GPU 内存了，页缓存里那 36 GiB 只会占着统一内存，把别的进程（包括压测客户端）挤进交换分区。
2026-12-16 的运行里整台机器一直在换页，同一版本的端到端差异因此到了 8%。
posix_fadvise(DONTNEED) 只丢没被映射、没被改过的页，不需要 root，也不影响服务本身。
  用法：drop-weights-cache.py <模型目录>
"""
import os
import sys


def main(root: str) -> None:
    total = 0
    for d, _, files in os.walk(root):
        for name in files:
            try:
                fd = os.open(os.path.join(d, name), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                total += os.fstat(fd).st_size
            finally:
                os.close(fd)
    with open("/proc/meminfo") as f:
        avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
    print(f"rsi: 丢掉了 {total / 2**30:.1f} GiB 权重文件的页缓存，可用内存 {avail / 2**20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
