-- Self-checking testbench for mac_pipeline.
--
-- Feeds the hidden-layer dot products of real MNIST images (one term per
-- clock cycle, back to back) and compares every result with the NumPy
-- reference. Run it from build/vectors/, where python/export_vectors.py
-- writes mac_inputs.txt and mac_expected.txt.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use std.env.finish;

entity tb_mac_pipeline is
end entity;

architecture sim of tb_mac_pipeline is
    constant PERIOD : time := 10 ns;  -- 100 MHz, like the FPGA fabric clock

    signal clk          : std_logic := '0';
    signal rst          : std_logic := '1';
    signal in_valid     : std_logic := '0';
    signal in_first     : std_logic := '0';
    signal in_last      : std_logic := '0';
    signal pixel        : unsigned(7 downto 0) := (others => '0');
    signal weight       : signed(7 downto 0) := (others => '0');
    signal result       : signed(31 downto 0);
    signal result_valid : std_logic;
begin

    clk <= not clk after PERIOD / 2;

    dut : entity work.mac_pipeline
        port map (
            clk          => clk,
            rst          => rst,
            in_valid     => in_valid,
            in_first     => in_first,
            in_last      => in_last,
            pixel        => pixel,
            weight       => weight,
            result       => result,
            result_valid => result_valid
        );

    -- Drive one "pixel weight first last" line per clock cycle.
    stimulus : process
        file inputs : text open read_mode is "mac_inputs.txt";
        variable row                  : line;
        variable p, w, first, last    : integer;
    begin
        wait until rising_edge(clk);
        rst <= '0';

        while not endfile(inputs) loop
            readline(inputs, row);
            read(row, p);
            read(row, w);
            read(row, first);
            read(row, last);

            pixel    <= to_unsigned(p, pixel'length);
            weight   <= to_signed(w, weight'length);
            in_first <= '1' when first = 1 else '0';
            in_last  <= '1' when last = 1 else '0';
            in_valid <= '1';
            wait until rising_edge(clk);
        end loop;

        in_valid <= '0';
        for i in 1 to 10 loop
            wait until rising_edge(clk);
        end loop;
        report "FAIL: some results never came out of the pipeline" severity failure;
        wait;
    end process;

    -- Compare every finished dot product with the expected value.
    checker : process
        file expected_values : text open read_mode is "mac_expected.txt";
        variable row      : line;
        variable expected : integer;
        variable checked  : natural := 0;
        variable errors   : natural := 0;
    begin
        while not endfile(expected_values) loop
            wait until rising_edge(clk) and result_valid = '1';
            readline(expected_values, row);
            read(row, expected);

            if to_integer(result) /= expected then
                report "Mismatch on dot product " & integer'image(checked) &
                       ": got " & integer'image(to_integer(result)) &
                       ", expected " & integer'image(expected) severity error;
                errors := errors + 1;
            end if;
            checked := checked + 1;
        end loop;

        if errors /= 0 then
            report "FAIL: " & integer'image(errors) & " wrong dot products" severity failure;
        end if;
        report "PASS: " & integer'image(checked) &
               " dot products match the NumPy reference";
        finish;
    end process;

end architecture;
