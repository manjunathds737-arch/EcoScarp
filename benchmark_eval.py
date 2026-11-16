import sys
import os

sys.stdout.reconfigure(encoding='utf-8')
from utils.ai_engine import classify_image

benchmarks = [
    ('01_motherboard.jpg', 'Motherboard', 'electronic_waste'),
    ('02_laptop.jpg', 'Laptop', 'electronic_waste'),
    ('03_mobile_phone.jpg', 'Mobile Phone', 'electronic_waste'),
    ('04_copper_wire.webp', 'Copper Wire / Scrap', 'metal_scrap'),
    ('05_aluminium_scrap.jpeg', 'Aluminium Scrap', 'metal_scrap'),
    ('06_iron_scrap.jpg', 'Iron / Steel Scrap', 'metal_scrap'),
    ('07_plastic_bottle.jpg', 'Plastic Bottle / PET', 'plastic'),
    ('08_cardboard_box.jpg', 'Corrugated Cardboard / Box', 'paper_cardboard'),
    ('09_glass_bottle.jpg', 'Glass Bottle / Jar', 'glass'),
    ('10_mixed_ewaste.jpg', 'Mixed E-Waste', 'electronic_waste'),
    ('11_mixed_scrap.jpg', 'Mixed Scrap', 'metal_scrap'),
    ('12_unrelated_apple.jpg', 'Unrelated / Low Conf', 'special_handling'),
]

header = f"| {'Image':<24} | {'Expected Target':<25} | {'Predicted Item':<26} | {'Category':<18} | {'Conf':<6} | {'LowConf':<7} | {'Status':<6} |"
sep = '|' + '-'*26 + '|' + '-'*27 + '|' + '-'*28 + '|' + '-'*20 + '|' + '-'*8 + '|' + '-'*9 + '|' + '-'*8 + '|'
print(header)
print(sep)

passed = 0
for fname, target_label, target_cat in benchmarks:
    path = os.path.join('test_images', fname)
    res = classify_image(path)
    primary = res.get('primary', {})
    pred_item = primary.get('item_label', 'Unknown')
    pred_cat = primary.get('category_key', 'Unknown')
    conf = float(primary.get('confidence', 0.0))
    low_c = res.get('low_confidence', False)

    if fname == '12_unrelated_apple.jpg':
        is_match = low_c or (pred_cat == 'special_handling') or (pred_item in ('Unidentified Object', 'Unidentified'))
    elif 'mixed' in fname:
        is_match = res.get('is_mixed_waste', False) or (pred_cat in ('electronic_waste', 'metal_scrap'))
    else:
        is_match = (target_cat == pred_cat) or (target_label.lower() in pred_item.lower()) or (pred_item.lower() in target_label.lower())

    if is_match:
        passed += 1
        status = 'PASS'
    else:
        status = 'FAIL'

    print(f"| {fname:<24} | {target_label:<25} | {pred_item:<26} | {pred_cat:<18} | {conf:>5.1f}% | {str(low_c):<7} | {status:<6} |")

print(f"\nTotal passed: {passed}/{len(benchmarks)} ({passed*100//len(benchmarks)}%)")
