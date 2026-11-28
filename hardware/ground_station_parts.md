# Ground station: reference parts list

Reference configuration of one ground station for the paper *Multi-Physics Simulation Framework for Acoustic Detection and Localisation of Fixed-Wing UAVs Using Airborne and Ground-Based Microphone Arrays* (Sec. 8.7, Table 9).

Prices are single-unit prices at US retailers and distributors, read on 2026-11-28; they change over time and some items may be out of stock. Equivalent parts can be substituted.

The radio module is the 915 MHz (US) version; deployments in the EU need the 868 MHz version (RF Solutions LAMBDA62-8D) and an 868 MHz antenna.

## Parts

| # | Item | Model / product | Qty | Unit price (USD) | Total (USD) | Vendor | Link |
|---|---|---|---|---|---|---|---|
| 1 | Microphones (3) | Infineon IM69D130V01XTSA1 MEMS mic, PDM, SNR 69 dB(A), AOP 130 dB SPL | 3 | 2.77 | 8.31 | DigiKey US | <https://www.digikey.com/en/products/detail/infineon-technologies/IM69D130V01XTSA1/8030732> |
| 2 | Microphones (3) | DIY carrier PCB, 3 copies (≈ 15 × 15 mm) | 1 set | – | 1.75 | OSH Park (US) | <https://docs.oshpark.com/services/> |
| 3 | Microphones (3) | YAGEO CC0603KRX7R9BB104 0.1 µF 50 V X7R 0603 capacitor (cut tape) | 10 | 0.08 | 0.80 | DigiKey US | <https://www.digikey.com/en/products/detail/yageo/CC0603KRX7R9BB104/2103082> |
| 4 | Microphones (3) | Adafruit 392 break-away 0.1 in male header, 36-pin, 10-pack | 1 | 4.95 | 4.95 | Adafruit | <https://www.adafruit.com/product/392> |
| 5 | Microphones (3) | Adafruit 793 premium female/female jumper wires, 40 × 300 mm | 1 | 7.95 | 7.95 | Adafruit | <https://www.adafruit.com/product/793> |
| 6 | Multichannel USB audio interface (common sample clock) | miniDSP MCHStreamer Kit (PDM in, one clock, USB) | 1 | 105.00 | 105.00 | minidsp.com (USD) | <https://www.minidsp.com/products/usb-audio-interface/mchstreamer> |
| 7 | GNSS receiver (time pulse for synchronisation) | Adafruit Ultimate GPS breakout PA1616S (746), PPS pin | 1 | 29.95 | 29.95 | Adafruit | <https://www.adafruit.com/product/746> |
| 8 | Processing unit | Raspberry Pi 5, 4 GB | 1 | 110.00 | 110.00 | CanaKit | <https://www.canakit.com/raspberry-pi-5-4gb.html> |
| 9 | Processing unit | Official RPi A2 microSD 32 GB | 1 | 19.95 | 19.95 | PiShop.us | <https://www.pishop.us/product/raspberry-pi-sd-card-32gb/> |
| 10 | Processing unit | Pololu D36V28F5 12 V → 5 V buck converter, 3.2 A | 1 | 23.95 | 23.95 | Pololu | <https://www.pololu.com/product/3782> |
| 11 | 9-axis inertial sensor | Adafruit BNO085 9-DOF breakout (4754) | 1 | 29.50 | 29.50 | Adafruit | <https://www.adafruit.com/product/4754> |
| 12 | Anemometer | DFRobot SEN0658 2-D ultrasonic, RS485 Modbus | 1 | 229.00 | 229.00 | DigiKey US | <https://www.digikey.com/en/products/detail/dfrobot/SEN0658/27526988> |
| 13 | Anemometer | Waveshare industrial USB–RS485 (FT232RNL), SKU 17286 | 1 | 12.99 | 12.99 | waveshare.com (USD) | <https://www.waveshare.com/usb-to-rs485.htm> |
| 14 | Temperature sensor | Adafruit SHT45 breakout (5665), ±0.1 °C | 1 | 12.50 | 12.50 | Adafruit | <https://www.adafruit.com/product/5665> |
| 15 | Temperature sensor | Ambient Weather WH31-SRS solar radiation shield with bracket | 1 | 22.39 | 22.39 | ambientweather.com (US) | <https://ambientweather.com/wh31-srs-solar-radiation-shield> |
| 16 | Low-power radio | RF Solutions LAMBDA62C-9S, SX1262, **915 MHz** | 1 | 20.49 | 20.49 | DigiKey US | <https://www.digikey.com/en/products/detail/rf-solutions/LAMBDA62C-9S/9749699> |
| 17 | Low-power radio | TE Linx ANT-916-CW-HWR-SMA whip antenna | 1 | 12.69 | 12.69 | DigiKey US | <https://www.digikey.com/en/products/detail/te-connectivity-linx/ANT-916-CW-HWR-SMA/1139580> |
| 18 | Low-power radio | TE Linx CSH-SGFB-100-UFFR u.FL–SMA pigtail | 1 | 5.84 | 5.84 | DigiKey US | <https://www.digikey.com/en/products/detail/te-connectivity-linx/CSH-SGFB-100-UFFR/13147634> |
| 19 | Low-power radio | Adafruit 1609 Perma-Proto half-size PCB (carrier for the LoRa module, GNSS/IMU wiring) | 1 | 4.50 | 4.50 | Adafruit | <https://www.adafruit.com/product/1609> |
| 20 | Windscreens (3) | NTi Audio 600 040 109 foam windscreen, 90 mm, for 1/2 in microphones | 3 | 36.00 | 108.00 | NTi Audio US shop | <https://us.shop.nti-audio.com/products/1-2-windscreen-90mm> |
| 21 | Array head | goBilda 4100-0810-0300 aluminium tube 8 mm ID × 10 mm OD × 300 mm, clear anodised, 23 g (3 arms of 0.23 m) | 3 | 5.99 | 17.97 | goBilda (US) | <https://www.gobilda.com/4100-series-aluminum-tube-8mm-id-x-10mm-od-300mm-length> |
| 22 | Array head | Polymaker PolyLite ASA black filament, 1.75 mm, 1 kg (3D-printed hub and arm brackets) | 1 | 26.99 | 26.99 | MatterHackers (US) | <https://www.matterhackers.com/store/l/polymaker-polylite-asa-black-175mm-1kg/sk/M4QCXUKG> |
| 23 | Array head | Hammond 1554W2GY IP68 box 180 × 180 × 60 mm (Pi, capture, IMU, GNSS at the head) | 1 | 38.99 | 38.99 | DigiKey US | <https://www.digikey.com/en/products/detail/hammond-manufacturing/1554W2GY/10481597> |
| 24 | Array head | Heyco 3207 PG7 nylon cable gland, IP68, cable 2.9–6.35 mm | 10 | 1.049 | 10.49 | DigiKey US | <https://www.digikey.com/en/products/detail/heyco-products-corporation/3207/15906733> |
| 25 | Array head | Cerrowire 241-1202A 16/2 stranded low-voltage landscape wire, 25 ft (12 V lead down the mast) | 1 | 15.00 | 15.00 | Home Depot | <https://www.homedepot.com/p/Cerrowire-25-ft-16-2-Black-Stranded-Low-Voltage-Landscape-Lighting-Wire-241-1202A/303289100> |
| 26 | Power | VEVOR 100 W mono panel kit | 1 | 90.99 | 90.99 | vevor.com (US) | <https://www.vevor.com/solar-panels-c_12515/vevor-100w-monocrystalline-solar-panel-kit-12v-solar-panel-charge-controller-p_010202318883> |
| 27 | Power | Renogy Voyager 20 A PWM controller RCC20VOYP-G1 (IP67, lithium mode) | 1 | 42.27 | 42.27 | Home Depot | <https://www.homedepot.com/p/Renogy-12-24-Volt-Voyager-20-Amp-PWM-Waterproof-Solar-Charge-Controller-RCC20VOYP-G1/312154300> |
| 28 | Power | VEVOR HD12506 12 V 50 Ah LiFePO4 with BMS | 1 | 125.90 | 125.90 | vevor.com (US) | <https://www.vevor.com/deep-cycle-battery-c_12146/12v-50ah-deep-cycle-lifepo4-battery-bms-lithium-iron-phosphate-battery-for-rv-p_010996102463> |
| 29 | Power | NOCO HM318BKS snap-top battery box with strap, Group 24–31, vented (ground box) | 1 | 27.64 | 27.64 | etrailer.com | <https://www.etrailer.com/Battery-Boxes/NOCO/329-HM318BKS.html> |
| 30 | Power | Littelfuse FHAC0001ZXJ in-line ATO fuse holder, 20 A, 32 1 | 7.37 | 7.37 | DigiKey US | <https://www.digikey.com/en/products/detail/littelfuse-commercial-vehicle-products/FHAC0001ZXJ/2004062> |
| 31 | Power | Littelfuse 0ATO015.V 15 A ATO blade fuse | 2 | 1.35 | 2.70 | DigiKey US | <https://www.digikey.com/en/products/detail/littelfuse-inc/0ATO015-V/2519127> |
| 32 | Power | Renogy RNG-TRAYCB-8FT-10 10 AWG tray cable pair, 8 ft, battery ring terminals | 1 | 15.09 | 15.09 | Home Depot | <https://www.homedepot.com/p/Renogy-8-ft-10-AWG-Charge-Controller-and-Battery-Connector-Tray-Cables-RNG-TRAYCB-8FT-10/310330268> |
| 33 | Mast | Yard Gard 17 ga chain-link top rail 1-3/8 in × 10 ft 6 in, swaged | 2 | 22.99 | 45.98 | North 40 Outfitters | <https://north40.com/yard-gard-17-ga-chain-link-top-rail-13-8-x-106> |
| 34 | Mast | STI DBR-187-100 3/16 in polyester guy rope, 100 ft | 1 | 22.99 | 22.99 | DX Engineering | <https://www.dxengineering.com/parts/SYN-DBR-187-100> |
| 35 | Mast | Midwest Air Tech 901111A screw-in earth anchor 3 × 15 in | 3 | 11.99 | 35.97 | K&K Hardware | <https://kkhardware.com/p/earth-anchor-red-099713911116> |
| 36 | Mast | 3 Star EZ 50 turnbuckle, 1/4 in eye bolts (guy tensioners) | 3 | 3.05 | 9.15 | 3starinc.com | <https://www.3starinc.com/turnbuckle_for_620_guy_wire_tensioning_of_antenna_mast.html> |
| 37 | Mast | 3 Star EZ 43-A 3-way down-guy ring, adjustable collar, screw eyes | 1 | 8.95 | 8.95 | 3starinc.com | <https://www.3starinc.com/adjustable-3-way-down-guy-ring-for-125-inch-antenna-mast.html> |
| 38 | Mast | National Hardware N222-117 round U-bolt, 1/4 in, 1-3/8 in wide × 4 in, zinc | 5 | 2.85 | 14.25 | Zoro | <https://www.zoro.com/national-hardware-round-u-bolt-14-1-38-in-wd-4-in-ht-zinc-plated-steel-n222-117/i/G905311819/> |
| 39 | Mast | Zoro Select 2NPA1 rubber vibration isolator, 1/4-20 male studs, 50 lb | 3 | 2.49 | 7.47 | Zoro | <https://www.zoro.com/zoro-select-vibration-isolator-50-lb-max-14-20-rubber-2npa1/i/G2859647/> |
| 40 | Mast | Advanced Cable Ties AL-11-50-0-C, 11 in, UV black nylon, 100 pk | 1 | 7.29 | 7.29 | Zoro | <https://www.zoro.com/advance-cable-ties-11-50lb-uv-blk-cab-tie-100bg-al-11-50-0-c/i/G900000312/> |
| 41 | Mast | Bolt Depot hex bolt 1/4-20 × 2-1/2 in, 18-8 stainless (#134) | 2 | 0.47 | 0.94 | Bolt Depot | <https://boltdepot.com/Product-Details?product=134> |
| 42 | Mast | Bolt Depot nylon-insert lock nut 1/4-20, 18-8 stainless (#2554) | 2 | 0.16 | 0.32 | Bolt Depot | <https://boltdepot.com/Product-Details?product=2554> |
| 43 | Mast | #4 rebar 1/2 in × 2 ft, 6-per-bundle, EHD5914415 (base pin) | 1 | 22.60 | 22.60 | Home Depot | <https://www.homedepot.com/p/1-2-in-x-2-ft-4-Rebar-6-Per-Bundle-EHD5914415/302243567> |

## Summary by item

| Item | Total (USD) |
|---|---|
| Microphones (3) | 23.76 |
| Multichannel USB audio interface (common sample clock) | 105.00 |
| GNSS receiver (time pulse for synchronisation) | 29.95 |
| Processing unit | 153.90 |
| 9-axis inertial sensor | 29.50 |
| Anemometer | 241.99 |
| Temperature sensor | 34.89 |
| Low-power radio | 43.52 |
| Windscreens (3) | 108.00 |
| Array head | 109.44 |
| Power | 311.96 |
| Mast | 175.91 |
| **Total** | **1367.82** |

**Not included:** shipping, taxes, tariffs, labour, installation survey, fusion node and radio gateway, lightning protection, 3D-printer access.
