#define _GNU_SOURCE
#include <dlfcn.h>
#include <netinet/in.h>
#include <string.h>
#include <stdlib.h>
#include <sys/socket.h>

static long configured_port(const char *name) {
    const char *configured = getenv(name);
    char *end = NULL;
    long target = configured ? strtol(configured, &end, 10) : -1;
    if (!configured || end == configured || *end != '\0' || target <= 0 || target > 65535)
        return -1;
    return target;
}

static long redirected_port(uint16_t original) {
    if (original == 29998)
        return configured_port("SOCIALNAV_MCP_REDIRECT_PORT");
    if (original == 1985)
        return configured_port("SOCIALNAV_TRACE_REDIRECT_PORT");
    return -1;
}

/* Only the privately launched indoor UE loads this shim. The v3.1 binary
 * hardcodes MCP 29998 and Trace control 1985; redirect both without changing
 * shared executable bytes. */
int bind(int fd, const struct sockaddr *address, socklen_t length) {
    static int (*original)(int, const struct sockaddr *, socklen_t);
    if (!original) original = dlsym(RTLD_NEXT, "bind");
    if (address && address->sa_family == AF_INET && length >= sizeof(struct sockaddr_in)) {
        struct sockaddr_in local;
        memcpy(&local, address, sizeof(local));
        long target = redirected_port(ntohs(local.sin_port));
        if (target > 0) {
            local.sin_port = htons((uint16_t)target);
            return original(fd, (struct sockaddr *)&local, sizeof(local));
        }
    }
    if (address && address->sa_family == AF_INET6 && length >= sizeof(struct sockaddr_in6)) {
        struct sockaddr_in6 local;
        memcpy(&local, address, sizeof(local));
        long target = redirected_port(ntohs(local.sin6_port));
        if (target > 0) {
            local.sin6_port = htons((uint16_t)target);
            return original(fd, (struct sockaddr *)&local, sizeof(local));
        }
    }
    return original(fd, address, length);
}
