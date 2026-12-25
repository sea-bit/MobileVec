#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
FILE *fopen(const char *path, const char *mode) {
    static FILE *(*original)(const char *, const char *);
    if (!original)
        original = dlsym(RTLD_NEXT, "fopen");
    if (!strcmp(path, "/proc/self/io") ||
        (getenv("DISK_STATUS_MARK") && !strcmp(path, "/proc/self/status"))) {
        struct timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        fprintf(stderr, "ENERGY_IO,%lld.%09ld\n", (long long)t.tv_sec, t.tv_nsec);
    }
    return original(path, mode);
}
