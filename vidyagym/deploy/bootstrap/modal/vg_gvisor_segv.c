#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stddef.h>
#include <ucontext.h>

/* Modal gVisor delivers SIGSEGV with REG_TRAPNO == 0 instead of 14 (TRAP_x86_PAGEFLT).
 * Wine's ntdll segv_handler rejects trapno 0 and converts normal handled page faults
 * (e.g. Mono/Unity null checks & guard pages) into fatal EXCEPTION_ILLEGAL_INSTRUCTION crashes.
 */
static void (*real_segv_action)(int, siginfo_t *, void *) = NULL;
static int (*real_sigaction)(int, const struct sigaction *, struct sigaction *) = NULL;

static void wrapped_segv_action(int sig, siginfo_t *info, void *ucontext) {
    if (ucontext) {
        ucontext_t *uc = (ucontext_t *)ucontext;
        if (uc->uc_mcontext.gregs[REG_TRAPNO] == 0) {
            uc->uc_mcontext.gregs[REG_TRAPNO] = 14; /* TRAP_x86_PAGEFLT */
        }
    }
    if (real_segv_action) {
        real_segv_action(sig, info, ucontext);
    }
}

int sigaction(int signum, const struct sigaction *act, struct sigaction *oldact) {
    if (!real_sigaction) {
        real_sigaction = dlsym(RTLD_NEXT, "sigaction");
    }
    if (signum == SIGSEGV && act && (act->sa_flags & SA_SIGINFO) &&
        act->sa_sigaction && act->sa_sigaction != wrapped_segv_action) {
        struct sigaction wrapped = *act;
        real_segv_action = act->sa_sigaction;
        wrapped.sa_sigaction = wrapped_segv_action;
        return real_sigaction(signum, &wrapped, oldact);
    }
    return real_sigaction(signum, act, oldact);
}
