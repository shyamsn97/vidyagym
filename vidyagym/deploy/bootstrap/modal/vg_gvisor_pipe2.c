#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

/* Modal gVisor rejects O_DIRECT on pipe2(2) with EINVAL, which trips Steam's
 * controllerxinput_linux.cpp assert. Retry without O_DIRECT when that happens.
 */
int pipe2(int pipefd[2], int flags) {
    static int (*real_pipe2)(int[2], int) = NULL;
    if (!real_pipe2) {
        real_pipe2 = dlsym(RTLD_NEXT, "pipe2");
    }
    int r = real_pipe2(pipefd, flags);
    if (r < 0 && errno == EINVAL && (flags & O_DIRECT)) {
        r = real_pipe2(pipefd, flags & ~O_DIRECT);
    }
    return r;
}
