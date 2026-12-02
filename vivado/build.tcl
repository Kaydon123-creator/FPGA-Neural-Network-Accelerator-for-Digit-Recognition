# Build the PYNQ-Z2 bitstream:  ARM  <->  AXI DMA  <->  HLS accelerator.
#
# Run from the repository root, after `make hls` has packaged the IP:
#     vivado -mode batch -source vivado/build.tcl
#
# Output: pynq/overlay/digit_accel.bit + digit_accel.hwh (the pair PYNQ loads).

set root     [file normalize [file dirname [info script]]/..]
set ip_repo  $root/build/hls/hls/impl/ip
set proj_dir $root/build/vivado
set overlay  $root/pynq/overlay

# 1. Project for the Zynq-7020 of the PYNQ-Z2
create_project digit_accel $proj_dir -part xc7z020clg400-1 -force
if {[llength [get_board_parts -quiet tul.com.tw:pynq-z2:part0:1.0]] > 0} {
    set_property BOARD_PART tul.com.tw:pynq-z2:part0:1.0 [current_project]
}

# 2. Make the HLS accelerator visible in the IP catalog
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog -rebuild

# 3. Block design (Zynq PS + AXI DMA + accelerator) and its HDL wrapper
source $root/vivado/block_design.tcl
set bd [get_files design_1.bd]
generate_target all $bd
add_files -norecurse [make_wrapper -files $bd -top]
set_property top design_1_wrapper [current_fileset]

# 4. Synthesis, place & route, bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
open_run impl_1
report_utilization -file $proj_dir/utilization.rpt
report_timing_summary -file $proj_dir/timing.rpt

# 5. Copy the bitstream and the hardware handoff next to the PYNQ driver
file mkdir $overlay
file copy -force $proj_dir/digit_accel.runs/impl_1/design_1_wrapper.bit $overlay/digit_accel.bit
file copy -force $proj_dir/digit_accel.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh $overlay/digit_accel.hwh
puts "Overlay ready in $overlay"
