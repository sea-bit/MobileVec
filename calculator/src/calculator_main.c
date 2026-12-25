#include "calculator_test.h"
#include "AEEStdErr.h"
#include "dsp_capabilities_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>


static int usage(const char *app) {
    fprintf(stderr, "%s [-d domain] [-U 0|1] [-r 0|1] [-q 0|1] [-n count]\n", app);
    return 2;
}

int main(int argc, char **argv) {
    int domain_id = -1, local = 0, allow_unsigned = 1, n = 1;
    for (int opt; (opt = getopt(argc, argv, "d:r:U:n:q:")) >= 0;) {
        if (!optarg)
            return usage(argv[0]);
        char *end;
        long value = strtol(optarg, &end, 10);
        if (end == optarg || *end || value < -1 || value > INT32_MAX)
            return usage(argv[0]);
        switch (opt) {
        case 'n':
            n = (int)value;
            break;
        case 'U':
            allow_unsigned = (int)value;
            break;
        case 'd':
            domain_id = (int)value;
            break;
        case 'r':
            local = (int)value;
            break;
        case 'q':
            break;
        default:
            return usage(argv[0]);
        }
    }
    if (n <= 0 || (unsigned)local > 1 || (unsigned)allow_unsigned > 1)
        return usage(argv[0]);
    if (domain_id < 0 && get_dsp_support(&domain_id) != AEE_SUCCESS)
        domain_id = 3;
    if (!is_valid_domain_id(domain_id, 0))
        return usage(argv[0]);
    bool unsigned_pd = allow_unsigned && is_unsignedpd_supported(domain_id);
    int status = calculator_test(local, domain_id, n, unsigned_pd);
    if (status)
        fprintf(stderr, "MobileVec failed (%d)\n", status);
    return status != 0;
}
