# Parse verification

```
manual                 pages  strict  matched   rate  verdict
-------------------------------------------------------------
apple_watch              292      13       13  100%  PASS
bosch_oven                46      20       18   90%  PASS
dell_coffeemaker          42      15       15  100%  PASS
dewalt_saw                28      18       18  100%  PASS
dji_mavic_pro             64      18       18  100%  PASS
dyson_v12                 11      25       17   68%  FAIL: 1 gold pages absent, snippet rate low
electrolux_oven           62      28        0    0%  SKIP: scoring=none, page labels unused
ford_mach_e              497      10       10  100%  PASS
heat_pump_dryer           77      21        0    0%  SKIP: scoring=none, page labels unused
hilti_hammer              16      24        1    4%  SKIP: scoring=none, page labels unused
laptop_lenovo_tc_x1       84      24       24  100%  PASS
lg_home_theater           29      16       16  100%  PASS
makita_drill              20      19       18   95%  PASS
miele_dishwasher         120      24       22   92%  PASS
nintendo_2ds_xl           32      23       23  100%  PASS
omron_monitor             26      28       24   86%  PASS
prusa_3d-printer          65      21       20   95%  PASS
samsung_phone_zfold      172      20       20  100%  PASS
spot_boston_dynamics      52      13       13  100%  PASS
tesla_model_s            300       6        3   50%  SKIP: scoring=answers_only, page labels unused
-------------------------------------------------------------
16/20 parsed; 289/307 strict snippets matched (94.1%)
```
