# Test plan: rules and criteria fixed before the main test (17 December 2026)

This file lists the rules of the plan. SHA-256 of the original plan file: 18d2d429fc1305dd9174fab9dbaed1af133cab592f67dc876f6c31ccb4757615

## Test set
All recordings of PhysioNet Challenge 2020 from Georgia and CPSC-Extra with a code of second-degree, third-degree or unspecified atrioventricular block and no code of atrial fibrillation or flutter (83 recordings; two duplicates removed). First 10 s of each recording. No recording of these sources was used in training or development. The recording is the unit.

## Reference
Five blinded automated readers, same protocol, at least three of five marks within 60 ms. Twenty hidden check recordings with human P labels. Condition for use: consensus sensitivity and PPV of at least 90% on LUDB and sensitivity of at least 80% on the windows with block (MIT-BIH 231 and 107). No PPV for recording 107, because its annotation is incomplete. The label file is frozen before any method is run on the test recordings.

## Method and comparators
All levels are chosen on the 62 development recordings (`data/settings.json`). Method: mean of both network ensembles, atrial-clock decoder (cost 1.0, spread 0.07), rhythm check (ratio at least 0.5, at least three observed positions), level 0.03 on the train and 0.20 elsewhere. The rhythm check was added to the plan before the test; the criteria stayed the same, and the version without the check is reported next to it. Comparators: one level on the same networks; networks trained with synthetic ECGs; NeuroKit2 wavelet and prominence delineators on lead II and with a vote of 12 leads.

## Criteria
Matching within 150 ms, one to one; 95% confidence intervals from 10,000 bootstrap samples of recordings. All criteria have to be met:
1. F1 score over all P waves higher than that of each toolbox variant.
2. Sensitivity for non-conducted P waves higher than that of each toolbox variant and of synthetic-ECG training with the atrial clock.
3. Sensitivity for conducted P waves at least 80%, and not more than 10 points below any toolbox variant.
4. PPV at least 85%.
5. F1 score higher than with one level on the same networks.

One run. No setting is changed afterwards, and the result is reported whatever it is.

## Further analyses named in the plan
Comparison with one level at equal PPV; results by source and type of block; tolerance of 50 ms; results without recordings of complete block and for P waves clear of QRS complex and T wave (more than 400 ms after and more than 60 ms before a QRS complex); alarms in 800 newly drawn Chapman-Ningbo recordings without second- or third-degree block (seed 2031); Zhejiang recordings with human P labels in lead II.

## Added after the main test
Rule-based detector for dissociated P waves, networks with usual training, two other network families, a second training seed, the second reading without rhythm guidance, results by type of block and conduction, MIT-BIH recordings, other constants of the decoder, the difference to one level without complete block, P waves close to a QRS complex or T wave, other limits of the conduction rule, other bounds of the rhythm check, usual training on the Zhejiang recordings, agreement of the type of block with the cardiologist.
