## T=256, B fixed at 16  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9408  B 0.9446;  highest recall over knobs: A 0.9408  B 0.9446
tune A -> B: knobs [13, 18, 27, 44]  tuned-set 76.047  other-set 76.495
   per target (tuned): [np.float64(56.16), np.float64(57.2), np.float64(59.63), np.float64(63.77), np.float64(98.52), np.float64(98.52), np.float64(98.52)]  margins ['+0.0050', '+0.0058', '+0.0042', '+0.0046', 'MISS', 'MISS', 'MISS']
   per target (other): [np.float64(56.17), np.float64(59.79), np.float64(59.79), np.float64(64.13), np.float64(98.52), np.float64(98.52), np.float64(98.52)]  margins ['+0.0052', '+0.0576', '+0.0076', '+0.0186', 'MISS', 'MISS', 'MISS']
tune B -> A: knobs [13, 19, 27, 39]  tuned-set 76.022  other-set 81.044
   per target (tuned): [np.float64(56.17), np.float64(57.61), np.float64(59.79), np.float64(63.01), np.float64(98.52), np.float64(98.52), np.float64(98.52)]  margins ['+0.0052', '+0.0064', '+0.0076', '+0.0066', 'MISS', 'MISS', 'MISS']
   per target (other): [np.float64(56.16), np.float64(57.43), np.float64(59.63), np.float64(98.52), np.float64(98.52), np.float64(98.52), np.float64(98.52)]  margins ['+0.0050', '+0.0112', '+0.0042', 'MISS', 'MISS', 'MISS', 'MISS']

## T=256, B fixed at 64  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9912  B 0.9922;  highest recall over knobs: A 0.9912  B 0.9922
tune A -> B: knobs [11, 15, 21, 30, 46, 80]  tuned-set 66.402  other-set 62.749
   per target (tuned): [np.float64(56.56), np.float64(57.2), np.float64(58.42), np.float64(60.89), np.float64(64.71), np.float64(68.51), np.float64(98.52)]  margins ['+0.0136', '+0.0066', '+0.0048', '+0.0058', '+0.0050', '+0.0050', 'MISS']
   per target (other): [np.float64(57.41), np.float64(58.85), np.float64(58.85), np.float64(61.51), np.float64(65.23), np.float64(68.7), np.float64(68.7)]  margins ['+0.0490', '+0.0528', '+0.0028', '+0.0156', '+0.0166', '+0.0106', '+0.0006']
tune B -> A: knobs [12, 16, 22, 29, 41, 61]  tuned-set 66.407  other-set 71.047
   per target (tuned): [np.float64(56.81), np.float64(57.61), np.float64(59.1), np.float64(61.23), np.float64(64.24), np.float64(67.33), np.float64(98.52)]  margins ['+0.0112', '+0.0116', '+0.0088', '+0.0104', '+0.0048', '+0.0048', 'MISS']
   per target (other): [np.float64(56.69), np.float64(57.37), np.float64(58.68), np.float64(60.62), np.float64(66.92), np.float64(98.52), np.float64(98.52)]  margins ['+0.0262', '+0.0152', '+0.0130', '+0.0016', '+0.0212', 'MISS', 'MISS']

## T=256, B = max(16, ceil(knob/2))  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9958  B 0.9938;  highest recall over knobs: A 0.9960  B 0.9938
tune A -> B: knobs [13, 18, 27, 39, 58, 94, 153]  tuned-set 63.138  other-set 63.689
   per target (tuned): [np.float64(56.16), np.float64(57.2), np.float64(59.63), np.float64(62.82), np.float64(66.34), np.float64(69.18), np.float64(70.64)]  margins ['+0.0050', '+0.0058', '+0.0042', '+0.0058', '+0.0044', '+0.0042', '+0.0042']
   per target (other): [np.float64(56.17), np.float64(59.79), np.float64(59.79), np.float64(63.25), np.float64(66.77), np.float64(69.35), np.float64(70.7)]  margins ['+0.0052', '+0.0576', '+0.0076', '+0.0212', '+0.0180', '+0.0080', '+0.0034']
tune B -> A: knobs [13, 19, 27, 36, 51, 79]  tuned-set 66.984  other-set 67.680
   per target (tuned): [np.float64(56.17), np.float64(57.61), np.float64(59.79), np.float64(62.44), np.float64(65.76), np.float64(68.58), np.float64(98.52)]  margins ['+0.0052', '+0.0064', '+0.0076', '+0.0044', '+0.0068', '+0.0050', 'MISS']
   per target (other): [np.float64(56.16), np.float64(57.43), np.float64(59.63), np.float64(65.28), np.float64(68.37), np.float64(68.37), np.float64(98.52)]  margins ['+0.0050', '+0.0112', '+0.0042', '+0.0468', '+0.0302', '+0.0002', 'MISS']

## T=256, B = max(16, ceil(1.5 knob))  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9964  B 0.9956;  highest recall over knobs: A 0.9964  B 0.9956
tune A -> B: knobs [12, 16, 22, 31, 45, 74, 92]  tuned-set 61.998  other-set 62.350
   per target (tuned): [np.float64(56.01), np.float64(56.83), np.float64(58.31), np.float64(60.94), np.float64(64.55), np.float64(68.17), np.float64(69.18)]  margins ['+0.0040', '+0.0044', '+0.0082', '+0.0088', '+0.0050', '+0.0052', '+0.0042']
   per target (other): [np.float64(57.08), np.float64(57.08), np.float64(58.79), np.float64(61.64), np.float64(65.07), np.float64(68.39), np.float64(68.39)]  margins ['+0.0516', '+0.0016', '+0.0024', '+0.0168', '+0.0140', '+0.0126', '+0.0026']
tune B -> A: knobs [13, 17, 23, 29, 41, 58, 90]  tuned-set 62.043  other-set 62.926
   per target (tuned): [np.float64(56.28), np.float64(57.37), np.float64(59.07), np.float64(61.02), np.float64(64.23), np.float64(67.07), np.float64(69.26)]  margins ['+0.0168', '+0.0118', '+0.0124', '+0.0060', '+0.0042', '+0.0042', '+0.0044']
   per target (other): [np.float64(56.24), np.float64(57.09), np.float64(58.62), np.float64(63.72), np.float64(66.64), np.float64(69.09), np.float64(69.09)]  margins ['+0.0114', '+0.0174', '+0.0162', '+0.0458', '+0.0218', '+0.0124', '+0.0024']

## T=256, B = max(16, 3 knob)  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9964  B 0.9956;  highest recall over knobs: A 0.9964  B 0.9956
tune A -> B: knobs [11, 15, 21, 30, 43, 70, 92]  tuned-set 62.020  other-set 62.550
   per target (tuned): [np.float64(56.07), np.float64(56.87), np.float64(58.41), np.float64(61.1), np.float64(64.39), np.float64(68.0), np.float64(69.3)]  margins ['+0.0120', '+0.0046', '+0.0048', '+0.0088', '+0.0050', '+0.0050', '+0.0042']
   per target (other): [np.float64(57.11), np.float64(58.84), np.float64(58.84), np.float64(61.65), np.float64(64.89), np.float64(68.26), np.float64(68.26)]  margins ['+0.0458', '+0.0528', '+0.0028', '+0.0168', '+0.0118', '+0.0128', '+0.0028']
tune B -> A: knobs [12, 16, 22, 28, 41, 56, 82]  tuned-set 62.037  other-set 62.521
   per target (tuned): [np.float64(56.32), np.float64(57.38), np.float64(59.12), np.float64(61.03), np.float64(64.46), np.float64(66.98), np.float64(68.97)]  margins ['+0.0068', '+0.0096', '+0.0086', '+0.0050', '+0.0066', '+0.0054', '+0.0044']
   per target (other): [np.float64(56.18), np.float64(57.12), np.float64(58.7), np.float64(64.0), np.float64(64.0), np.float64(68.82), np.float64(68.82)]  margins ['+0.0230', '+0.0142', '+0.0128', '+0.0508', '+0.0008', '+0.0114', '+0.0014']

## T=256, B = max(16, 6 knob)  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9964  B 0.9956;  highest recall over knobs: A 0.9964  B 0.9956
tune A -> B: knobs [11, 15, 21, 29, 42, 70, 92]  tuned-set 62.353  other-set 62.870
   per target (tuned): [np.float64(56.59), np.float64(57.57), np.float64(59.07), np.float64(61.35), np.float64(64.55), np.float64(68.05), np.float64(69.3)]  margins ['+0.0140', '+0.0090', '+0.0072', '+0.0044', '+0.0044', '+0.0050', '+0.0042']
   per target (other): [np.float64(57.74), np.float64(59.44), np.float64(59.44), np.float64(61.86), np.float64(64.99), np.float64(68.31), np.float64(68.31)]  margins ['+0.0494', '+0.0544', '+0.0044', '+0.0134', '+0.0098', '+0.0128', '+0.0028']
tune B -> A: knobs [12, 16, 21, 28, 41, 56, 82]  tuned-set 62.396  other-set 62.399
   per target (tuned): [np.float64(56.92), np.float64(58.0), np.float64(59.44), np.float64(61.55), np.float64(64.78), np.float64(67.1), np.float64(68.98)]  margins ['+0.0104', '+0.0108', '+0.0044', '+0.0066', '+0.0086', '+0.0054', '+0.0044']
   per target (other): [np.float64(56.82), np.float64(57.79), np.float64(59.07), np.float64(61.09), np.float64(64.36), np.float64(68.83), np.float64(68.83)]  margins ['+0.0266', '+0.0172', '+0.0072', '+0.0004', '+0.0014', '+0.0114', '+0.0014']

## T=512, B = max(16, 3 knob)  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9964  B 0.9956;  highest recall over knobs: A 0.9964  B 0.9958
tune A -> B: knobs [12, 16, 22, 30, 44, 70, 92]  tuned-set 62.294  other-set 63.124
   per target (tuned): [np.float64(56.77), np.float64(57.52), np.float64(58.84), np.float64(61.14), np.float64(64.56), np.float64(67.96), np.float64(69.26)]  margins ['+0.0136', '+0.0072', '+0.0104', '+0.0062', '+0.0056', '+0.0044', '+0.0042']
   per target (other): [np.float64(57.76), np.float64(59.29), np.float64(61.66), np.float64(61.66), np.float64(65.05), np.float64(68.22), np.float64(68.22)]  margins ['+0.0466', '+0.0496', '+0.0626', '+0.0126', '+0.0134', '+0.0128', '+0.0028']
tune B -> A: knobs [13, 17, 23, 29, 41, 55, 82]  tuned-set 62.325  other-set 62.646
   per target (tuned): [np.float64(57.14), np.float64(58.01), np.float64(59.58), np.float64(61.38), np.float64(64.43), np.float64(66.82), np.float64(68.93)]  margins ['+0.0122', '+0.0070', '+0.0088', '+0.0076', '+0.0064', '+0.0044', '+0.0042']
   per target (other): [np.float64(56.94), np.float64(57.7), np.float64(59.1), np.float64(60.86), np.float64(66.37), np.float64(68.78), np.float64(68.78)]  margins ['+0.0242', '+0.0220', '+0.0170', '+0.0022', '+0.0208', '+0.0112', '+0.0012']

## T=512, B = max(32, 6 knob)  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9964  B 0.9956;  highest recall over knobs: A 0.9964  B 0.9956
tune A -> B: knobs [11, 15, 21, 30, 43, 70, 92]  tuned-set 62.456  other-set 62.916
   per target (tuned): [np.float64(56.94), np.float64(57.73), np.float64(59.05), np.float64(61.48), np.float64(64.58), np.float64(68.08), np.float64(69.35)]  margins ['+0.0114', '+0.0066', '+0.0066', '+0.0076', '+0.0046', '+0.0050', '+0.0042']
   per target (other): [np.float64(57.9), np.float64(59.39), np.float64(59.39), np.float64(62.0), np.float64(65.05), np.float64(68.33), np.float64(68.33)]  margins ['+0.0442', '+0.0558', '+0.0058', '+0.0188', '+0.0122', '+0.0128', '+0.0028']
tune B -> A: knobs [13, 16, 21, 28, 40, 56, 82]  tuned-set 62.414  other-set 63.240
   per target (tuned): [np.float64(57.44), np.float64(58.12), np.float64(59.39), np.float64(61.41), np.float64(64.43), np.float64(67.08), np.float64(69.03)]  margins ['+0.0220', '+0.0076', '+0.0058', '+0.0068', '+0.0042', '+0.0056', '+0.0044']
   per target (other): [np.float64(57.28), np.float64(57.92), np.float64(59.05), np.float64(64.0), np.float64(66.66), np.float64(68.88), np.float64(68.88)]  margins ['+0.0334', '+0.0148', '+0.0066', '+0.0476', '+0.0230', '+0.0114', '+0.0014']

## Spilled IVF-PQ16 (step 1, flat routing), for reference  (R = max(200, ceil(0.003 n)), margin 0.004)
max recall (knob 200): A 0.9964  B 0.9956;  highest recall over knobs: A 0.9964  B 0.9956
tune A -> B: knobs [11, 15, 21, 29, 42, 70, 92]  tuned-set 62.830  other-set 63.170
   per target (tuned): [np.float64(58.3), np.float64(58.74), np.float64(59.66), np.float64(61.46), np.float64(64.4), np.float64(67.98), np.float64(69.25)]  margins ['+0.0148', '+0.0088', '+0.0074', '+0.0044', '+0.0044', '+0.0050', '+0.0042']
   per target (other): [np.float64(58.89), np.float64(59.99), np.float64(59.99), np.float64(61.96), np.float64(64.86), np.float64(68.24), np.float64(68.24)]  margins ['+0.0490', '+0.0560', '+0.0060', '+0.0130', '+0.0098', '+0.0128', '+0.0028']
tune B -> A: knobs [12, 16, 21, 28, 41, 56, 82]  tuned-set 62.830  other-set 62.849
   per target (tuned): [np.float64(58.48), np.float64(59.04), np.float64(59.99), np.float64(61.69), np.float64(64.66), np.float64(67.02), np.float64(68.93)]  margins ['+0.0100', '+0.0112', '+0.0060', '+0.0062', '+0.0086', '+0.0054', '+0.0044']
   per target (other): [np.float64(58.4), np.float64(58.87), np.float64(59.66), np.float64(61.24), np.float64(64.22), np.float64(68.78), np.float64(68.78)]  margins ['+0.0276', '+0.0170', '+0.0074', '+0.0004', '+0.0014', '+0.0114', '+0.0014']
