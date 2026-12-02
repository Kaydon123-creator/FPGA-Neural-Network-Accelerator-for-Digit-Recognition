"""Python driver for the accelerator, running on the PYNQ-Z2 board.

    from digit_accel import DigitAccelerator
    accel = DigitAccelerator()
    digits = accel.predict(images)        # images: (N, 784) uint8

One call = one DMA transfer: the pixels of all N images go to the FPGA,
and N x 10 scores come back.
"""

from pathlib import Path

import numpy as np
from pynq import Overlay, allocate

INPUTS, OUTPUTS = 784, 10
BITSTREAM = Path(__file__).resolve().parent / "overlay" / "digit_accel.bit"


class DigitAccelerator:
    def __init__(self, bitstream=BITSTREAM, max_images=10000):
        self.overlay = Overlay(str(bitstream))
        self.dma = self.overlay.axi_dma_1
        self.accel = self.overlay.HLS_accel_1

        # Physically contiguous buffers that the DMA can read and write.
        self.pixels = allocate(shape=(max_images, INPUTS), dtype=np.uint8)
        self.scores_out = allocate(shape=(max_images, OUTPUTS), dtype=np.int32)

    def scores(self, images):
        """(N, 784) uint8 images -> (N, 10) int32 scores, computed on the FPGA."""
        images = np.asarray(images, dtype=np.uint8).reshape(-1, INPUTS)
        n = len(images)
        self.pixels[:n] = images

        # Tell the accelerator how many images are coming, then start it.
        self.accel.register_map.num_images = n
        self.accel.register_map.CTRL.AP_START = 1

        # Receive channel first, so the scores always have somewhere to go.
        self.dma.recvchannel.transfer(self.scores_out, nbytes=n * OUTPUTS * 4)
        self.dma.sendchannel.transfer(self.pixels, nbytes=n * INPUTS)
        self.dma.sendchannel.wait()
        self.dma.recvchannel.wait()

        return np.array(self.scores_out[:n])

    def predict(self, images):
        """(N, 784) uint8 images -> (N,) predicted digits."""
        return self.scores(images).argmax(axis=1)
