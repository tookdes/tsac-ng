/* Portable option parsing for the command line. */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
struct option { const char *name; int has_arg; int *flag; int val; };
#define no_argument       0
#define required_argument 1
static char *optarg = NULL;
static int optind = 1;
static int getopt_long(int argc, char *const argv[], const char *optstring,
                       const struct option *longopts, int *longindex) {
    static const char *cluster;
    if (!cluster && optind >= argc) return -1;
    const char *arg = cluster ? NULL : argv[optind];
    if (!cluster) {
        if (!arg || arg[0] != '-' || arg[1] == '\0') return -1;
        if (strcmp(arg, "--") == 0) { optind++; return -1; }
        if (arg[1] == '-') {
            const char *name = arg + 2;
            for (int i = 0; longopts && longopts[i].name; i++) {
                size_t nlen = strlen(longopts[i].name);
                if (strncmp(name, longopts[i].name, nlen) == 0 &&
                    (name[nlen] == '\0' || name[nlen] == '=')) {
                    if (longopts[i].has_arg == no_argument && name[nlen] == '=') return '?';
                    if (longindex) *longindex = i;
                    optind++;
                    if (longopts[i].has_arg == required_argument) {
                        if (name[nlen] == '=') optarg = (char *)(name + nlen + 1);
                        else if (optind < argc) optarg = argv[optind++];
                        else return '?';
                    }
                    return longopts[i].val;
                }
            }
            optind++;
            return '?';
        }
        cluster = arg + 1;
        optind++;
    }
    char c = *cluster++;
    const char *p = strchr(optstring, c);
    if (!p || c == ':' || c == '+') return '?';
    if (p[1] == ':') {
        if (*cluster) optarg = (char *)cluster;
        else if (optind < argc) optarg = argv[optind++];
        else return '?';
        cluster = NULL;
    } else if (!*cluster) cluster = NULL;
    return (int)c;
}
#else
#include <unistd.h>
#include <getopt.h>
#endif
