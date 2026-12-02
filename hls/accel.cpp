#include "accel.h"
#include "weights.h"

// Fully-connected layer = matrix-vector product y = x * W + b.
//
// The outer loop is pipelined with II=1: the hardware takes a new input value
// x[i] every clock cycle and multiplies it by a whole row of W at once, so
// all OUT multiply-accumulates of that cycle run in parallel.
template <int IN, int OUT>
static void dense(const uint8_t x[IN], const int8_t w[IN][OUT],
                  const int32_t bias[OUT], int32_t y[OUT]) {
    int32_t acc[OUT];
#pragma HLS ARRAY_PARTITION variable=acc type=complete

    for (int j = 0; j < OUT; ++j) {
#pragma HLS UNROLL
        acc[j] = bias[j];
    }

    for (int i = 0; i < IN; ++i) {
#pragma HLS PIPELINE II=1
        for (int j = 0; j < OUT; ++j) {
#pragma HLS UNROLL
            acc[j] += x[i] * w[i][j];
        }
    }

    for (int j = 0; j < OUT; ++j) {
#pragma HLS UNROLL
        y[j] = acc[j];
    }
}

// ReLU, then scale the 32-bit sum back to an 8-bit activation.
static uint8_t requantize(int32_t acc) {
    if (acc <= 0) return 0;
    int32_t value = acc >> HIDDEN_SHIFT;
    return value > 255 ? 255 : value;
}

static void classify_one_image(hls::stream<pixel_beat> &in,
                               hls::stream<score_beat> &out, bool last_image) {
    uint8_t pixels[INPUTS];
    int32_t hidden_sums[HIDDEN];
    uint8_t hidden[HIDDEN];
    int32_t scores[OUTPUTS];
#pragma HLS ARRAY_PARTITION variable=hidden_sums type=complete
#pragma HLS ARRAY_PARTITION variable=hidden type=complete
#pragma HLS ARRAY_PARTITION variable=scores type=complete

    // 1. Receive the image: one pixel per clock cycle.
    for (int i = 0; i < INPUTS; ++i) {
#pragma HLS PIPELINE II=1
        pixels[i] = in.read().data;
    }

    // 2. Hidden layer: 784 x 64 matrix, 64 MACs in parallel.
    dense<INPUTS, HIDDEN>(pixels, W1, B1, hidden_sums);
    for (int j = 0; j < HIDDEN; ++j) {
#pragma HLS UNROLL
        hidden[j] = requantize(hidden_sums[j]);
    }

    // 3. Output layer: 64 x 10 matrix, 10 MACs in parallel.
    dense<HIDDEN, OUTPUTS>(hidden, W2, B2, scores);

    // 4. Send the 10 scores back.
    for (int j = 0; j < OUTPUTS; ++j) {
#pragma HLS PIPELINE II=1
        score_beat beat;
        beat.data = scores[j];
        beat.keep = -1;
        beat.strb = -1;
        beat.user = 0;
        beat.id = 0;
        beat.dest = 0;
        beat.last = last_image && (j == OUTPUTS - 1);
        out.write(beat);
    }
}

void HLS_accel(hls::stream<pixel_beat> &INPUT_STREAM,
               hls::stream<score_beat> &OUTPUT_STREAM,
               int num_images) {
#pragma HLS INTERFACE axis port=INPUT_STREAM
#pragma HLS INTERFACE axis port=OUTPUT_STREAM
#pragma HLS INTERFACE s_axilite port=num_images bundle=CONTROL_BUS
#pragma HLS INTERFACE s_axilite port=return bundle=CONTROL_BUS

    // Split each weight matrix by column: every parallel MAC gets its own ROM.
#pragma HLS ARRAY_PARTITION variable=W1 dim=2 type=complete
#pragma HLS ARRAY_PARTITION variable=B1 type=complete
#pragma HLS ARRAY_PARTITION variable=W2 dim=2 type=complete
#pragma HLS ARRAY_PARTITION variable=B2 type=complete

    for (int n = 0; n < num_images; ++n) {
        classify_one_image(INPUT_STREAM, OUTPUT_STREAM, n == num_images - 1);
    }
}
