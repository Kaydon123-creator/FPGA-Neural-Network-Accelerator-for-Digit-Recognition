#ifndef ACCEL_H
#define ACCEL_H

#include <ap_axi_sdata.h>
#include <hls_stream.h>
#include <stdint.h>

// Network shape: 28x28 pixels -> 64 hidden neurons -> 10 digit scores
const int INPUTS = 784;
const int HIDDEN = 64;
const int OUTPUTS = 10;

// AXI-Stream beats exchanged with the AXI DMA (see vivado/block_design.tcl):
// one 8-bit pixel per input beat, one 32-bit score per output beat.
typedef ap_axiu<8, 4, 5, 5> pixel_beat;
typedef ap_axiu<32, 4, 5, 5> score_beat;

// Classifies `num_images` images back to back.
// In : num_images x 784 pixels (uint8)
// Out: num_images x 10 scores  (int32), TLAST on the very last score.
// The predicted digit is the index of the highest score.
void HLS_accel(hls::stream<pixel_beat> &INPUT_STREAM,
               hls::stream<score_beat> &OUTPUT_STREAM,
               int num_images);

#endif
