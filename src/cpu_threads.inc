
/* Thread worker: conv1d over a slice of output channels. */
static void *conv1d_thread(void *arg) {
    Conv1dJob *j = (Conv1dJob *)arg;
    int Co_sub = j->oc_end - j->oc_start;
    if (Co_sub <= 0) return NULL;
    j->kernel(
        j->o + j->oc_start * j->T,
        j->x,
        j->w + j->oc_start * j->Ci * j->K,
        j->b ? j->b + j->oc_start : NULL,
        j->T, j->K, j->Ci, Co_sub
    );
    return NULL;
}

/* Parallel conv1d: split output channels across threads */
/* Parallel conv1d: split output channels across threads.
 * Calls kernel function pointer for actual computation. */
static void conv1d_parallel(void (*kern)(float*,const float*,const float*,const float*,int,int,int,int),
                            float *o, const float *x, const float *w, const float *b,
                            int T, int K, int Ci, int Co, int n_threads)
{
    if (n_threads <= 1 || n_threads > Co / 2) {
        kern(o, x, w, b, T, K, Ci, Co);
        return;
    }
    int nt = (n_threads < Co) ? n_threads : Co;
    tsac_thread_t *tid = (tsac_thread_t *)malloc((size_t)nt * sizeof(tsac_thread_t));
    Conv1dJob *jobs = (Conv1dJob *)malloc((size_t)nt * sizeof(Conv1dJob));
    if (!tid || !jobs) {
        free(tid); free(jobs);
        kern(o, x, w, b, T, K, Ci, Co);
        return;
    }
    int launched = 0;
    int per = (Co + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        jobs[t] = (Conv1dJob){
            .oc_start = t * per,
            .oc_end   = (t + 1) * per < Co ? (t + 1) * per : Co,
            .o = o, .x = x, .w = w, .b = b,
            .T = T, .K = K, .Ci = Ci, .Co = Co,
            .kernel = kern
        };
        tsac_start_or_run(tid, &launched, conv1d_thread, &jobs[t]);
    }
    for (int t = 0; t < launched; t++) tsac_thread_join(tid[t]);
    free(tid);
    free(jobs);
}

/* Thread worker: conv_transpose parallel over output channels */
typedef struct {
    int oc_start, oc_end;
    float *o;
    const float *x, *w;
    int Ti, To, K, Ci, Co, stride;
    void (*kernel)(float*,const float*,const float*,int,int,int,int,int,int);
} Convt1dJob;

/* Thread worker: convtranspose1d over a slice of output channels. */
static void *convt1d_thread(void *arg) {
    Convt1dJob *j = (Convt1dJob *)arg;
    int Co_sub = j->oc_end - j->oc_start;
    if (Co_sub <= 0) return NULL;
    j->kernel(
        j->o + j->oc_start * j->To,
        j->x,
        j->w + j->oc_start * j->Ci * j->K,
        j->Ti, j->To, j->K, j->Ci, Co_sub, j->stride
    );
    return NULL;
}

/* Parallel convtranspose1d: split output channels across threads. */
static void convt1d_parallel(void (*kern)(float*,const float*,const float*,int,int,int,int,int,int),
                             float *o, const float *x, const float *w,
                             int Ti, int To, int K, int Ci, int Co, int stride, int n_threads)
{
    memset(o, 0, (size_t)Co * To * sizeof(float));
    if (n_threads <= 1 || n_threads > Co / 2) {
        kern(o, x, w, Ti, To, K, Ci, Co, stride);
        return;
    }
    int nt = (n_threads < Co) ? n_threads : Co;
    tsac_thread_t *tid = (tsac_thread_t *)malloc((size_t)nt * sizeof(tsac_thread_t));
    Convt1dJob *jobs = (Convt1dJob *)malloc((size_t)nt * sizeof(Convt1dJob));
    if (!tid || !jobs) {
        free(tid); free(jobs);
        kern(o, x, w, Ti, To, K, Ci, Co, stride);
        return;
    }
    int launched = 0;
    int per = (Co + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        jobs[t] = (Convt1dJob){
            .oc_start = t * per,
            .oc_end   = (t + 1) * per < Co ? (t + 1) * per : Co,
            .o = o, .x = x, .w = w,
            .Ti = Ti, .To = To, .K = K, .Ci = Ci, .Co = Co, .stride = stride,
            .kernel = kern
        };
        tsac_start_or_run(tid, &launched, convt1d_thread, &jobs[t]);
    }
    for (int t = 0; t < launched; t++) tsac_thread_join(tid[t]);
    free(tid);
    free(jobs);
}

/* Thread worker: snake parallel over elements */
typedef struct {
    int start, end;
    float *o;
    const float *x, *a;
    int C, T;
} SnakeJob;

/* Thread worker: snake activation over [C, T] layout. */
static void *snake_thread(void *arg) {
    SnakeJob *j = (SnakeJob *)arg;
    int T = j->T > 0 ? j->T : 1;
    for (int i = j->start; i < j->end; i++) {
        int c = i / T;
        if (c >= j->C) c = j->C - 1;
        float v = j->x[i], al = j->a[c];
        float sa = sinf(al * v);
        j->o[i] = v + (sa * sa) / (al + 1e-9f);
    }
    return NULL;
}

/* Parallel snake activation: x + sin^2(alpha*x)/alpha per element in [C, T] layout. */
static void snake_parallel(float *o, const float *x, const float *a, int n, int C, int n_threads) {
    if (n_threads <= 1 || n_threads > n / 1024 || C <= 0) {
        snake_s(o, x, a, n, C);
        return;
    }
    int nt = n_threads;
    int T = n / C;
    tsac_thread_t *tid = (tsac_thread_t *)malloc((size_t)nt * sizeof(tsac_thread_t));
    SnakeJob *jobs = (SnakeJob *)malloc((size_t)nt * sizeof(SnakeJob));
    if (!tid || !jobs) {
        free(tid); free(jobs);
        snake_s(o, x, a, n, C);
        return;
    }
    int launched = 0;
    int per = (n + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        jobs[t] = (SnakeJob){
            .start = t * per,
            .end   = (t + 1) * per < n ? (t + 1) * per : n,
            .o = o, .x = x, .a = a, .C = C, .T = T
        };
        tsac_start_or_run(tid, &launched, snake_thread, &jobs[t]);
    }
    for (int t = 0; t < launched; t++) tsac_thread_join(tid[t]);
    free(tid);
    free(jobs);
}

/* Thread worker: add parallel over elements */
typedef struct {
    int start, end;
    float *o;
    const float *x, *y;
} AddJob;

/* Thread worker: element-wise addition (used for residual connections). */
static void *add_thread(void *arg) {
    AddJob *j = (AddJob *)arg;
    for (int i = j->start; i < j->end; i++)
        j->o[i] = j->x[i] + j->y[i];
    return NULL;
}

/* Parallel element-wise addition: o = x + y. */
static void add_parallel(float *o, const float *x, const float *y, int n, int n_threads) {
    if (n_threads <= 1 || n_threads > n / 2048) {
        for (int i = 0; i < n; i++) o[i] = x[i] + y[i];
        return;
    }
    int nt = n_threads;
    tsac_thread_t *tid = (tsac_thread_t *)malloc((size_t)nt * sizeof(tsac_thread_t));
    AddJob *jobs = (AddJob *)malloc((size_t)nt * sizeof(AddJob));
    if (!tid || !jobs) {
        free(tid); free(jobs);
        for (int i = 0; i < n; i++) o[i] = x[i] + y[i];
        return;
    }
    int launched = 0;
    int per = (n + nt - 1) / nt;
