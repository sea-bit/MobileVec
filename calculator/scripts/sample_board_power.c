#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t stop;
static void done(int signo) {
    (void)signo;
    stop = 1;
}
static int64_t ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
        exit(2);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static int64_t value(int fd) {
    char s[128];
    ssize_t n = pread(fd, s, sizeof(s) - 1, 0);
    if (n <= 0)
        return INT64_MIN;
    s[n] = '\0';
    char *tail;
    errno = 0;
    int64_t x = strtoll(s, &tail, 10);
    return errno || tail == s ? INT64_MIN : x;
}
int main(int argc, char **argv) {
    unsigned int interval = argc == 2 ? atoi(argv[1]) : 200;
    if (interval < 100 || interval > 5000)
        return 2;
    const char *paths[] = {
        "/sys/class/power_supply/usb/voltage_now",     "/sys/class/power_supply/usb/current_now",
        "/sys/class/power_supply/usb/online",          "/sys/class/power_supply/battery/voltage_now",
        "/sys/class/power_supply/battery/current_now", "/sys/class/power_supply/battery/charge_counter",
        "/sys/class/power_supply/wireless/online",
    };
    size_t n = sizeof(paths) / sizeof(paths[0]);
    int fd[7];
    for (size_t i = 0; i < n; i++) {
        fd[i] = open(paths[i], O_RDONLY | O_CLOEXEC);
        if (fd[i] < 0)
            perror(paths[i]);
    }
    if (fd[0] < 0 || fd[1] < 0 || fd[2] < 0 || fd[3] < 0 || fd[4] < 0)
        return 3;
    signal(SIGTERM, done);
    signal(SIGINT, done);
    setvbuf(stdout, NULL, _IOLBF, 0);
    puts("monotonic_ns,sample_span_us,usb_uV,usb_uA,usb_online,battery_uV,battery_uA,battery_uAh,wireless_"
         "online");
    const int64_t period = 1000000LL * interval;
    int64_t tick = ns();
    while (!stop) {
        int64_t v[7], t0 = ns(), t1;
        for (size_t i = 0; i < n; i++)
            v[i] = value(fd[i]);
        t1 = ns();
        printf("%" PRId64 ",%" PRId64, (t0 + t1) / 2, (t1 - t0) / 1000);
        for (size_t i = 0; i < n; i++) {
            if (v[i] == INT64_MIN)
                putchar(',');
            else
                printf(",%" PRId64, v[i]);
        }
        putchar('\n');
        tick += period;
        while (tick < t1)
            tick += period;
        struct timespec ts = {tick / 1000000000, tick % 1000000000};
        while (!stop && clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {
        }
    }
    for (size_t i = 0; i < n; i++)
        if (fd[i] >= 0)
            close(fd[i]);
    return 0;
}
