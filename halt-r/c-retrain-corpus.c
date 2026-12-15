/* c-retrain-corpus.c -- deterministic tiny-vocab retrain corpus generator (Track T).
 *
 * Why C: stdlib-only, single cc -O2 build in seconds, byte-exact with
 * scratch/halt-r/make-arith.py LCG (a=1664525, c=1013904223, m=2^32).
 * Emits arith-style "%02d+%02d=%03d\n" lines + spec (vocab V, matchFree).
 * Parity: in-session JS mirror of the same LCG/shuffle/format (V=13,
 * 2500+2500 lines, matchFree=1.0 24993/24993) matches make-arith.py asserts
 * before any PUT; runner `cc -O2 -Wall` is the compile gate.
 * Usage: ./c-retrain-corpus --out /tmp/retrain --copies 1 --w 8
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static uint32_t lcg_state;
static double lcg_next(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (double)lcg_state / 4294967296.0;
}

static void shuffled(int *a, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(lcg_next() * (i + 1));
        int t = a[i]; a[i] = a[j]; a[j] = t;
    }
}

int main(int argc, char **argv) {
    const char *out = "/tmp/retrain";
    int copies = 1, W = 8;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--copies") && i + 1 < argc) copies = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
    }
    lcg_state = 1234u;
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "mkdir -p %s", out);
    if (system(cmd) != 0) { fprintf(stderr, "mkdir failed\n"); return 2; }

    /* train pairs 0-49, test pairs 50-99 */
    int train_pairs[2500][2], test_pairs[2500][2], k = 0;
    for (int x = 0; x < 50; x++) for (int y = 0; y < 50; y++) { train_pairs[k][0] = x; train_pairs[k][1] = y; k++; }
    k = 0;
    for (int x = 50; x < 100; x++) for (int y = 50; y < 100; y++) { test_pairs[k][0] = x; test_pairs[k][1] = y; k++; }

    int order[2500];
    for (int i = 0; i < 2500; i++) order[i] = i;
    shuffled(order, 2500);
    /* test lines: one shuffled copy */
    char test_lines[2500][11];
    for (int i = 0; i < 2500; i++) {
        int p = order[i];
        snprintf(test_lines[i], sizeof(test_lines[i]), "%02d+%02d=%03d\n",
                 test_pairs[p][0], test_pairs[p][1], test_pairs[p][0] + test_pairs[p][1]);
    }
    /* train lines: `copies` shuffled copies */
    int ntrain = 2500 * copies;
    char (*train_lines)[11] = malloc((size_t)ntrain * 11);
    if (!train_lines) return 3;
    int t = 0;
    for (int c = 0; c < copies; c++) {
        for (int i = 0; i < 2500; i++) order[i] = i;
        shuffled(order, 2500);
        for (int i = 0; i < 2500; i++) {
            int p = order[i];
            snprintf(train_lines[t], 11, "%02d+%02d=%03d\n",
                     train_pairs[p][0], train_pairs[p][1], train_pairs[p][0] + train_pairs[p][1]);
            t++;
        }
    }
    char p1[1024], p2[1024];
    snprintf(p1, sizeof(p1), "%s/retrain-train.txt", out);
    snprintf(p2, sizeof(p2), "%s/retrain-full.txt", out);
    FILE *f = fopen(p1, "w");
    if (!f) return 4;
    for (int i = 0; i < ntrain; i++) fputs(train_lines[i], f);
    fclose(f);
    f = fopen(p2, "w");
    if (!f) return 4;
    for (int i = 0; i < ntrain; i++) fputs(train_lines[i], f);
    for (int i = 0; i < 2500; i++) fputs(test_lines[i], f);
    fclose(f);

    /* vocab + matchFree over W-windows */
    int seen[128] = {0};
    for (int i = 0; i < ntrain; i++) for (int j = 0; j < 10; j++) seen[(unsigned char)train_lines[i][j]] = 1;
    int V = 0;
    for (int i = 0; i < 128; i++) if (seen[i]) V++;
    /* naive window sets via byte compare (corpora are small: <=250k chars) */
    size_t train_len = (size_t)ntrain * 10, test_len = 25000;
    char *train_txt = malloc(train_len + 1), *test_txt = malloc(test_len + 1);
    if (!train_txt || !test_txt) return 5;
    for (int i = 0; i < ntrain; i++) memcpy(train_txt + (size_t)i * 10, train_lines[i], 10);
    for (int i = 0; i < 2500; i++) memcpy(test_txt + (size_t)i * 10, test_lines[i], 10);
    long tot = 0, nov = 0;
    for (size_t i = 0; i + (size_t)W <= test_len; i++) {
        tot++;
        int found = 0;
        for (size_t j = 0; j + (size_t)W <= train_len; j++) {
            if (!memcmp(test_txt + i, train_txt + j, (size_t)W)) { found = 1; break; }
        }
        if (!found) nov++;
    }
    double mf = tot ? (double)nov / (double)tot : 0.0;
    printf("train_lines=%d test_lines=2500 V=%d W=%d matchFree=%.4f\n", ntrain, V, W, mf);
    if (V > 200) { fprintf(stderr, "FAIL vocab blowup V=%d\n", V); return 6; }
    if (mf < 0.99) { fprintf(stderr, "FAIL matchFree=%.4f < 0.99\n", mf); return 7; }
    free(train_lines); free(train_txt); free(test_txt);
    printf("c-retrain-corpus: done\n");
    return 0;
}
