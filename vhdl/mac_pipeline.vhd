-- Pipelined multiply-accumulate (MAC) unit: the building block of a dense layer.
--
-- Takes one (pixel, weight) pair every clock cycle and computes the dot
-- product  sum(pixel * weight)  in two pipeline stages:
--
--   stage 1 (multiply)   : product <= pixel * weight
--   stage 2 (accumulate) : sum     <= sum + product   (restarts on the first term)
--
-- The finished sum appears on `result` (with result_valid = '1') two cycles
-- after its last term, while the next dot product already fills the pipeline:
-- there are no bubbles between dot products.

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity mac_pipeline is
    port (
        clk          : in  std_logic;
        rst          : in  std_logic;
        in_valid     : in  std_logic;
        in_first     : in  std_logic;              -- first term of a dot product
        in_last      : in  std_logic;              -- last term of a dot product
        pixel        : in  unsigned(7 downto 0);   -- activation, 0..255
        weight       : in  signed(7 downto 0);     -- weight, -127..127
        result       : out signed(31 downto 0);
        result_valid : out std_logic
    );
end entity;

architecture rtl of mac_pipeline is
    -- Stage 1: uint8 x int8 always fits in 17 signed bits
    signal product  : signed(16 downto 0);
    signal s1_valid : std_logic;
    signal s1_first : std_logic;
    signal s1_last  : std_logic;

    -- Stage 2
    signal sum      : signed(31 downto 0);
begin

    multiply : process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                s1_valid <= '0';
            else
                product  <= signed('0' & pixel) * weight;
                s1_valid <= in_valid;
                s1_first <= in_first;
                s1_last  <= in_last;
            end if;
        end if;
    end process;

    accumulate : process (clk)
    begin
        if rising_edge(clk) then
            result_valid <= '0';
            if rst = '1' then
                sum <= (others => '0');
            elsif s1_valid = '1' then
                if s1_first = '1' then
                    sum <= resize(product, sum'length);
                else
                    sum <= sum + product;
                end if;
                result_valid <= s1_last;
            end if;
        end if;
    end process;

    result <= sum;

end architecture;
