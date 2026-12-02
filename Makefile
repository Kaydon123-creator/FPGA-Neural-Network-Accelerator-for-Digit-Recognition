# FPGA Neural Network Accelerator for Digit Recognition
# Run `make help` to see every step, in order.

PYTHON  ?= python3
CXX     ?= g++
VECTORS := build/vectors

.PHONY: help all train quantize vectors csim vhdl hls cosim bitstream figures clean

help:
	@echo "Software (Python + NumPy):"
	@echo "  make train      Train the float network on MNIST"
	@echo "  make quantize   Quantize it to int8, write hls/weights.h"
	@echo "  make vectors    Write the test vectors for the testbenches"
	@echo "Verification:"
	@echo "  make csim       C++ testbench, 10,000 images vs NumPy (needs XILINX_HLS)"
	@echo "  make vhdl       VHDL MAC testbench (needs nvc)"
	@echo "Hardware (AMD Vitis / Vivado 2025.2):"
	@echo "  make hls        C-sim, synthesis and IP packaging"
	@echo "  make cosim      RTL co-simulation (first 100 images)"
	@echo "  make bitstream  Vivado build -> pynq/overlay/"
	@echo "Docs:"
	@echo "  make figures    Regenerate the images in docs/images/"

all: train quantize vectors csim vhdl

train:
	$(PYTHON) python/train.py

quantize:
	$(PYTHON) python/quantize.py

vectors:
	$(PYTHON) python/export_vectors.py

# XILINX_HLS is set by Vitis' settings64.sh and holds ap_int.h, hls_stream.h, ...
csim:
	@mkdir -p build
	$(CXX) -std=c++14 -O2 -Wno-unknown-pragmas -I$(XILINX_HLS)/include -Ihls \
		hls/accel.cpp hls/tb_accel.cpp -o build/tb_accel
	cd $(VECTORS) && ../tb_accel

vhdl:
	cd $(VECTORS) && nvc --std=2008 --work=../vhdl_work \
		-a ../../vhdl/mac_pipeline.vhd ../../vhdl/tb_mac_pipeline.vhd \
		-e tb_mac_pipeline -r

hls:
	cd hls && vitis-run --mode hls --csim --config hls_config.cfg --work_dir ../build/hls
	cd hls && v++ -c --mode hls --config hls_config.cfg --work_dir ../build/hls
	cd hls && vitis-run --mode hls --package --config hls_config.cfg --work_dir ../build/hls

cosim:
	cd hls && vitis-run --mode hls --cosim --config hls_config.cfg --work_dir ../build/hls

bitstream:
	vivado -mode batch -nojournal -nolog -source vivado/build.tcl

figures:
	$(PYTHON) python/figures.py

clean:
	rm -rf build
