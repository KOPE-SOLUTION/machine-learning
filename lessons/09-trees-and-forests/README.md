# 09 · Decision Trees, Random Forests และ overfitting

[กลับสารบัญ](../../README.md) · [Notebook](lesson.ipynb) · [Python](lesson.py)

**ต้นไม้ที่ทายชุดฝึกถูกทุกแถว จะทายข้อมูลใหม่ได้ดีแค่ไหน?** บทนี้เปรียบเทียบต้นไม้ตื้น ต้นไม้ลึก และ Random Forest ด้วย Accuracy และ Cross-validation (CV) ที่ใช้ใน [บท 08](../08-support-vector-machines/README.md)

## Decision Tree และ Random Forest ใช้กับงานอะไรได้บ้าง

ทั้งสองโมเดลเป็น **Supervised Learning** หลักการต่อไปนี้ใช้ทั้งในงานจำแนกคลาสและงานทำนายตัวเลข

- **Decision Tree (ต้นไม้ตัดสินใจ)** เมื่อทำนายข้อมูลหนึ่งแถว ต้นไม้ตรวจเงื่อนไขทีละข้อ แล้วเดินตามกิ่งจนถึงใบที่ให้คำทำนาย
- **Random Forest (ป่าสุ่ม)** ส่งข้อมูลแถวเดียวกันผ่าน Decision Tree หลายต้น แล้วรวมผลจากทุกต้นเป็นคำทำนายเดียว

| ประเภทตามงาน | Decision Tree | Random Forest |
|---|---|---|
| **Classification — จำแนกคลาส** เช่น สายพันธุ์ดอกไม้ | `DecisionTreeClassifier` | `RandomForestClassifier` |
| **Regression — ทำนายตัวเลข** เช่น ค่าบริการขนส่ง | `DecisionTreeRegressor` | `RandomForestRegressor` |

**โจทย์ของ EP9 หลัก** คือทำนายว่าแต่ละแถวอยู่คลาส 0 หรือ 1 จึงใช้ Classifier ส่วนตัวอย่างที่ใช้ Random Forest ทำนายตัวเลขอยู่ใน [บทเสริมเรื่องค่าขนส่ง](../../supplements/09-random-forest-regression/README.md)

## ข้อมูลในบท: หนึ่งแถวมี Features 10 ค่า

ใช้ `make_classification` สร้างข้อมูลจำลอง 800 แถว โดยหนึ่งแถวประกอบด้วย:

- **Features:** ตัวเลข 10 คอลัมน์ เรียกตามตำแหน่งว่า `feature_0` ถึง `feature_9`
- **Label:** คลาสจริงของแถวนั้น คือ 0 หรือ 1

เราแบ่งเป็น train 600 แถวสำหรับฝึกและทำ CV ส่วน test 200 แถวเก็บไว้ประเมินหลังเลือกโมเดล

## Decision Tree: ตรวจเงื่อนไขจนถึงใบ

ต้นไม้เรียนรู้ **คอลัมน์และค่าตัด** จากชุดฝึก เช่น `feature_3 ≤ 0.5` แล้วใช้เงื่อนไขแบ่งข้อมูลเป็นสองฝั่ง

- **Node — จุดในต้นไม้:** จุดที่มีเงื่อนไขจะส่งข้อมูลไปซ้ายเมื่อเงื่อนไขเป็นจริง; ไปขวาเมื่อไม่จริง
- **Root — ราก:** จุดตรวจเงื่อนไขแรกด้านบน
- **Leaf — ใบ:** จุดสิ้นสุดที่ใช้ให้คำทำนาย

**ตัวอย่างสมมติ:** ข้อมูลใหม่มี `feature_3 = 0.8` และ `feature_1 = 0.7`<br>ใช้ค่าทั้งสองเดินตามเงื่อนไขในต้นไม้ จนถึงใบที่ทายคลาส 1

![ต้นไม้สมมติเริ่มที่ราก feature_3 ไม่เกิน 0.5 ข้อมูลใหม่มีค่า 0.8 จึงไปขวา แล้วตรวจ feature_1 เท่ากับ 0.7 ซึ่งไม่เกิน 1.0 จึงไปซ้ายถึงใบคลาส 1 พร้อมระบุความลึก 0 1 และ 2](../../assets/figures/09-trees-and-forests-tree.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-tree.svg)

**สีส้มเน้นเส้นทางของข้อมูลแถวนี้** ไม่ได้บอกว่าทายผิด<br>เมื่อถึงใบ โมเดลเลือกคลาสที่มีสัดส่วนมากที่สุดในข้อมูลฝึกที่มาถึงใบนั้น

### ต้นไม้เลือกคอลัมน์และค่าตัดอย่างไร

เมื่อฝึกต้นไม้เพื่อจำแนกคลาส เราเลือกเกณฑ์ประเมินจุดแบ่งได้หลายแบบ เช่น **Gini impurity** หรือ **Entropy** บทนี้เลือก **Gini** เพื่อเปรียบเทียบค่าตัด **1.5** กับ **3.5** ในแต่ละครั้ง เราใช้ค่าตัดแบ่งแถวฝึกเป็นสองฝั่ง แล้วนับว่าแต่ละฝั่งมีคลาส 0 และคลาส 1 อย่างละกี่แถว จากนั้นจึงเทียบว่าค่าตัดไหนทำให้คลาสปะปนกันน้อยกว่า โดยคำนึงถึงจำนวนแถวของแต่ละฝั่งด้วย

- Gini เท่ากับ **0** เมื่อข้อมูลในจุดนั้นเป็นคลาสเดียวกันทั้งหมด
- สำหรับสองคลาส ถ้ามีจำนวนเท่ากัน จะได้ Gini **0.5**
- ตอนฝึก ต้นไม้ลองเงื่อนไขแบ่งข้อมูล แล้วเลือกเงื่อนไขที่ลด Gini ได้มากที่สุด ณ จุดที่กำลังแบ่ง โดยถ่วงตามจำนวนข้อมูลแต่ละฝั่ง

สำหรับสองคลาส ใช้ `Gini = 1 − p₀² − p₁²` โดย `p₀` และ `p₁` คือสัดส่วนของแต่ละคลาสในกลุ่มที่กำลังตรวจ

อ่านภาพจากแถวบนลงล่าง แต่ละคอลัมน์ในภาพคือหนึ่งตัวอย่าง เช่น feature เท่ากับ 1 คู่กับ label 0 ก่อนแบ่งมีคลาสละ 3 จาก 6 แถว จึงได้ **Gini เริ่มต้น 0.50**

ดูกรอบซ้ายก่อน เมื่อตัดที่ 1.5 แถวที่มีค่า feature มากกว่า 1.5 จะไปอยู่ฝั่งขวา คลาสจริงของห้าแถวนั้นคือ `[0, 0, 1, 1, 1]` ฝั่งนี้จึงมีคลาส 0 สองแถว และคลาส 1 สามแถว เราใช้สัดส่วน `2/5` กับ `3/5` คำนวณ Gini ของฝั่งขวา ส่วนกรอบขวาของภาพแสดงผลเมื่อลองตัดที่ 3.5

![ข้อมูลหกแถวมี feature 1 ถึง 6 และ labels 0 0 0 1 1 1 ค่าตัด 1.5 เหลือคลาสปนกันทางขวา ให้ Gini หลังแบ่ง 0.4 ส่วนค่าตัด 3.5 แยกสองคลาสออกจากกัน ให้ Gini หลังแบ่ง 0](../../assets/figures/09-trees-and-forests-gini.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-gini.svg)

<details>
<summary>ดูสูตรและแทนค่า Gini ทีละขั้น</summary>

1. **ก่อนแบ่ง:** มีคลาสละ 3 จาก 6 แถว จึงได้ `1 − (3/6)² − (3/6)² = 0.5`
2. **แบ่งที่ 1.5:** ซ้ายมีคลาส 0 เพียงแถวเดียว จึงได้ Gini = 0<br>ขวามีคลาส 0 สองแถวกับคลาส 1 สามแถว จึงได้ `1 − (2/5)² − (3/5)² = 0.48`
3. **รวมผลหลังแบ่งที่ 1.5:** ซ้ายมี 1/6 ของข้อมูล, ขวามี 5/6 จึงถ่วงจำนวนแถวเป็น `(1/6 × 0) + (5/6 × 0.48) = 0.4`<br>ลดจากเดิมได้ `0.5 − 0.4 = 0.1`
4. **แบ่งที่ 3.5:** ซ้ายเป็นคลาส 0 ทั้งสามแถว, ขวาเป็นคลาส 1 ทั้งสามแถว<br>ทั้งสองฝั่งได้ Gini = 0<br>รวมเป็น `(3/6 × 0) + (3/6 × 0) = 0` จึงลดได้ `0.5 − 0 = 0.5`

ดังนั้นค่าตัด **3.5** ลดความปะปนได้มากกว่าในตัวอย่างนี้<br>ต้นไม้เลือกเงื่อนไขทีละจุด ไม่ได้ลองต้นไม้ทุกโครงสร้างเพื่อหาแบบที่ดีที่สุดทั้งต้น

</details>

**Gini** ใช้เลือกจุดแบ่งตอนฝึก ส่วน **Accuracy** ใช้วัดว่าทายถูกกี่แถว

**มีเกณฑ์แบ่งแบบอื่นไหม?** สำหรับงานจำแนกคลาส อีกทางเลือกคือ **Entropy** ซึ่งวัดความไม่แน่นอนของคลาส ใน scikit-learn ตั้ง `criterion="entropy"` หรือ `"log_loss"` เพื่อใช้เกณฑ์เดียวกันนี้ ส่วนตัวอย่างและโค้ดในบทใช้ `criterion="gini"`

**จุดเด่น:** ต้นไม้ขนาดเล็กอ่านเส้นทางตัดสินใจได้ และรองรับความสัมพันธ์ที่ไม่เป็นเส้นตรง<br>**ข้อจำกัด:** ต้นไม้ลึกอาจแบ่งจนเข้ากับรายละเอียดเฉพาะชุดฝึกมากเกินไป แต่ทำนายข้อมูลใหม่ได้ไม่ดี เรียกว่า **overfitting**<br>นอกจากนี้ ข้อมูลฝึกเปลี่ยนเพียงเล็กน้อย ก็อาจทำให้กฎของต้นไม้เปลี่ยนมาก

## Random Forest: รวมผลจากต้นไม้หลายต้น

**Random Forest ใช้ Decision Tree หลายต้น** ร่วมกันทำนาย วิธีรวมโมเดลแบบนี้เรียกว่า **Ensemble Learning**

เมื่อทำนายคลาสด้วย `RandomForestClassifier` ของ scikit-learn ข้อมูลแถวเดียวกันจะผ่านต้นไม้ทุกต้น แต่ละต้นให้ความน่าจะเป็นของคลาส 0 และคลาส 1 จากใบที่แถวนั้นไปถึง จากนั้น Forest **เฉลี่ยความน่าจะเป็นของคลาส 0 จากทุกต้น** แล้วทำแบบเดียวกันกับคลาส 1 คลาสที่ได้ค่าเฉลี่ยสูงสุดคือคำทำนาย

Random Forest ทำให้ต้นไม้ต่างกันด้วยการสุ่มสองส่วน:

1. **สุ่มแถวแบบคืนกลับก่อนฝึกแต่ละต้น:** แถวเดิมอาจถูกเลือกซ้ำ และบางแถวอาจไม่ถูกเลือกในต้นนั้น
2. **สุ่มคอลัมน์ที่พิจารณาในแต่ละจุดแบ่ง:** แล้วเลือกคอลัมน์และค่าตัดที่ดีที่สุดจากตัวเลือกที่สุ่มมา ไม่ได้สุ่มคำตอบให้ข้อมูลใหม่

**วิธีอ่านภาพ** ส่งข้อมูลใหม่แถวเดียวกันผ่านต้นไม้ทั้งสองต้น สำหรับคลาส 0 ใบที่ไปถึงในต้นแรกมีตัวอย่างของคลาสนี้ 1 ใน 5 จึงได้ 0.2 ส่วนต้นที่สองมี 3 ใน 5 จึงได้ 0.6 อ่านบรรทัดล่างเพื่อดูค่าเฉลี่ยของแต่ละคลาส

![ต้นไม้แรกมีคลาส 0 หนึ่งจากห้ารายการได้ 0.2 และคลาส 1 สี่จากห้าได้ 0.8 ต้นที่สองมีคลาส 0 สามจากห้าได้ 0.6 และคลาส 1 สองจากห้าได้ 0.4 Forest เฉลี่ยคลาส 0 ได้ 0.4 และคลาส 1 ได้ 0.6 จึงเลือกคลาส 1 เพราะ 0.6 มากกว่า 0.4](../../assets/figures/09-trees-and-forests-ensemble.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-ensemble.svg)

### ทำไมการรวมต้นไม้จึงช่วยลด Overfitting และเมื่อไรยังเกิดได้

สมมติว่าในชุดฝึกมีไม่กี่แถวที่ `feature_0` มีค่าสูงและเป็นคลาส 1 ทั้งหมด ต้นไม้ต้นหนึ่งอาจสร้างกฎว่า “ถ้าค่านี้สูง ให้ทายคลาส 1” ทั้งที่ในข้อมูลใหม่ ค่าสูงอาจพบได้ทั้งสองคลาส

- **เมื่อการเฉลี่ยช่วยได้** ต้นอื่นอาจสุ่มได้แถวหรือคอลัมน์ต่างกัน จึงใช้กฎอื่นและให้ความน่าจะเป็นของคลาส 1 ต่ำกว่า เมื่อเฉลี่ยทุกต้น กฎที่บังเอิญใช้ได้ในชุดฝึกจึงมีอิทธิพลต่อคำทำนายน้อยลง
- **เมื่อ Forest ยังเกิด Overfitting ได้** ถ้าหลายต้นพบรูปแบบบังเอิญเดิมและใช้กฎคล้ายกัน ทุกต้นที่ใช้กฎนั้นจะให้ความน่าจะเป็นของคลาส 1 สูงไปในทิศทางเดียวกัน ค่าเฉลี่ยจึงยังอาจพาให้ทายข้อมูลใหม่ผิด แม้จะทายชุดฝึกได้ดี

ดูผลจากการทดลองในหัวข้อ [อ่านสัญญาณ Overfitting](#อ่านสัญญาณ-overfitting) ซึ่งเปรียบเทียบคะแนน train กับ CV ของทั้งสามโมเดล

**ข้อจำกัดด้านการใช้งาน** การฝึกหลายต้นใช้เวลาและหน่วยความจำมากขึ้น และการไล่ดูว่าทั้งป่าได้คำทำนายหนึ่งมาอย่างไรก็ยากกว่าการตามกฎของต้นเดียว

### Hyperparameters: ค่าที่เรากำหนดก่อนฝึก

ค่าต่อไปนี้ควบคุมวิธีสร้างต้นไม้ ส่วนคอลัมน์และค่าตัดในแต่ละจุดจะเรียนรู้ระหว่าง `fit`

| ค่า | ควบคุมอะไร | เมื่อเพิ่มค่า |
|---|---|---|
| `max_depth` | ความลึกสูงสุด; รากอยู่ที่ระดับ 0 | อนุญาตให้ตรวจเงื่อนไขต่อกันมากขึ้น และอาจ overfit |
| `min_samples_leaf` | จำนวนแถวขั้นต่ำที่ต้องเหลือในแต่ละใบ | จำกัดการสร้างใบเล็ก ๆ; มากเกินไปอาจเรียนรูปแบบได้ไม่พอ |
| `n_estimators` | จำนวนต้นไม้ใน Random Forest | ใช้ต้นไม้ร่วมกันมากขึ้น แต่เพิ่มเวลาและหน่วยความจำ ไม่ได้ทำให้แต่ละต้นลึกขึ้น |
| `max_features` | จำนวนคอลัมน์ที่สุ่มมาพิจารณาในแต่ละจุดแบ่งของ forest | มีคอลัมน์ให้เลือกมากขึ้น; ต้นไม้อาจคล้ายกันมากขึ้น |

`bootstrap=True` เปิดการสุ่มแถวแบบคืนกลับ ส่วน `criterion="gini"` เลือกเกณฑ์วัดความปะปนของคลาส

### ทำไมบทนี้ไม่มี StandardScaler และ Pipeline

- **StandardScaler** ต้นไม้แบ่งข้อมูลด้วยค่าตัดทีละคอลัมน์ เช่น เกณฑ์ 5 กก. กับ 5,000 กรัมแบ่งแถวได้เหมือนกัน จึงใช้หน่วยเดิมได้
- **Pipeline** ข้อมูลในบทเป็นตัวเลขพร้อมใช้ เราจึงส่งเข้าโมเดลได้โดยตรง หากต้องเติมค่าหายก่อนฝึก ก็ใช้ Pipeline ต่อขั้นเติมค่าเข้ากับโมเดลได้

## Train, CV และ Test ใช้ตอบคนละคำถาม

- **Train accuracy:** โมเดลทายข้อมูลที่ใช้ฝึกตัวเองได้ดีแค่ไหน
- **CV accuracy:** โมเดลทายส่วน validation ที่ไม่ได้ใช้ฝึกในรอบนั้นได้ดีแค่ไหน<br>ใช้เปรียบเทียบและเลือกโมเดล
- **Test accuracy:** หลังเลือกโมเดลแล้ว ทดสอบกับชุดที่กันไว้เพื่อประเมินครั้งสุดท้าย

<details>
<summary>ดูภาพการแบ่งข้อมูล 800 แถว และการเลือกโมเดลด้วย CV</summary>

![แบ่งข้อมูล 800 แถวเป็น train 600 และ test 200 ใช้ train ทำ CV ห้ารอบ แต่ละรอบฝึก 480 และตรวจ validation 120 เลือกค่าเฉลี่ย CV สูงสุด แล้วฝึกใหม่ด้วย train 600 ก่อนประเมิน test 200](../../assets/figures/09-trees-and-forests-validation-flow.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-validation-flow.svg)

</details>

ทั้งสามโมเดลใช้ fold เดียวกัน และแต่ละรอบเริ่มฝึกสำเนาโมเดลใหม่ ตามวิธีใน EP8

### อ่านสัญญาณ Overfitting

| คะแนนที่เห็น | สิ่งที่ควรพิจารณา |
|---|---|
| train สูง แต่ CV ต่ำกว่าอย่างชัดเจน | เป็นสัญญาณของ **Overfitting** โมเดลทายแถวที่ใช้ฝึกได้ดีกว่าแถวที่กันไว้ตรวจในแต่ละรอบ |
| train และ CV ต่ำทั้งคู่ | อาจ **Underfit:** เรียนรูปแบบได้ไม่พอ หรือ features อาจให้ข้อมูลไม่พอ |

ต้องดูว่าคะแนนเพียงพอต่อโจทย์หรือไม่ด้วย

ช่องว่างน้อยอย่างเดียวไม่ได้แปลว่าโมเดลดี เพราะคะแนนทั้งคู่อาจต่ำ

ภาพต่อไปใช้คะแนนจากการทดลองของบท โดยแต่ละแท่งเป็นค่าเฉลี่ยห้ารอบ:

![เปรียบเทียบ train และ CV ของต้นไม้ตื้น ต้นไม้ลึก และ forest ลูกศรชี้ช่องว่างของต้นไม้ลึกที่ train เท่ากับ 1 แต่ CV ประมาณ 0.737 ส่วน forest มี CV สูงที่สุด](../../assets/figures/09-trees-and-forests-cv-comparison.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-cv-comparison.svg)

**เทียบ Accuracy เฉลี่ยจาก 5 folds เดียวกัน**

- **ต้นไม้ลึก** ได้ train 100.0% และ CV 73.7% ห่างกัน 26.3 จุดเปอร์เซ็นต์
- **Random Forest** ได้ train 98.9% และ CV 81.5% ห่างกัน 17.4 จุดเปอร์เซ็นต์

ในชุดข้อมูลนี้ Forest ทายแถว validation ได้ดีขึ้น และช่องว่างระหว่าง train กับ CV แคบลง แต่คะแนน CV ยังต่ำกว่า train อยู่ 17.4 จุดเปอร์เซ็นต์ จึงยังเห็นสัญญาณว่า Forest เรียนรายละเอียดเฉพาะชุดฝึกได้ บทนี้เลือก Forest ไปฝึกด้วยชุดฝึกทั้ง 600 แถว เพราะได้ **CV Accuracy สูงที่สุดในสามโมเดล**

## Permutation importance: โมเดลพึ่งคอลัมน์ใด

**Permutation importance** วัดว่าโมเดลพึ่งข้อมูลในคอลัมน์หนึ่งมากแค่ไหน โดยเปรียบเทียบคะแนนก่อนและหลังสุ่มสลับค่าในคอลัมน์นั้น

ภาพนี้แสดง **การสลับหนึ่งครั้งของคอลัมน์เดียว** ในข้อมูลสมมติสามแถว ให้ตามเลข **30** ในคอลัมน์ `feature_1` จากตารางซ้ายไปตารางขวา

![ก่อนสลับ แถว A, B, C มี feature_1 เท่ากับ 10, 20, 30 หลังสลับเป็น 30, 10, 20 ตามลำดับ ส่วน feature_0 และ label จริงของแต่ละแถวอยู่ที่เดิม](../../assets/figures/09-trees-and-forests-shuffled-column.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-shuffled-column.svg)

เลข 30 ย้ายจากแถว C มาอยู่แถว A ข้อมูลที่ส่งให้โมเดลทำนายสำหรับแถว A จึงเปลี่ยนจาก `[2, 10]` เป็น `[2, 30]` ส่วนคำตอบจริงของแถว A ยังเป็นคลาส 0 เราใช้โมเดลที่ฝึกไว้ทำนายทุกแถวอีกครั้ง แล้วเทียบกับคำตอบจริงของแต่ละแถวเพื่อวัด Accuracy หลังสลับ

**เมื่อมี 10 features** ให้เก็บ Accuracy ของตารางเดิมไว้ก่อน แล้วตรวจทีละคอลัมน์ เริ่มจากสุ่มสลับเฉพาะ `feature_0` ข้ามแถว 8 ครั้ง วัดคะแนนทุกครั้งโดยให้คอลัมน์อื่นและ label อยู่ที่เดิม เมื่อเปลี่ยนไปตรวจ `feature_1` ให้เริ่มจากตารางเดิมอีกครั้ง แล้วสลับเฉพาะ `feature_1` ทำแบบนี้จนครบ `feature_9`

**ตัวอย่างสมมติ:** ก่อนสลับทายถูก 18 จาก 20 แถว; หลังสลับทายถูก 17 จาก 20 แถว จึงได้ Accuracy 0.90 กับ 0.85 ตามลำดับ

![ใช้โมเดลเดิมทำนายก่อนและหลังสลับคอลัมน์ ก่อนสลับทายถูก 18 จาก 20 ได้ accuracy 0.90 หลังสลับทายถูก 17 จาก 20 ได้ 0.85 คะแนนลดลง 0.05 หรือ 5 จุดเปอร์เซ็นต์](../../assets/figures/09-trees-and-forests-permutation-importance.png)

[เปิดภาพ SVG](../../assets/figures/09-trees-and-forests-permutation-importance.svg)

- **ลดลงมาก:** โมเดลพึ่งข้อมูลจากคอลัมน์นั้นมากในการทำนายชุดที่ตรวจ
- **ใกล้ศูนย์:** การสลับแทบไม่เปลี่ยนคะแนน อาจมีคอลัมน์อื่นให้ข้อมูลแทนได้
- **ติดลบ:** หลังสลับคะแนนกลับสูงขึ้น อาจเกิดจากความแปรปรวนในการสุ่มหรือคอลัมน์นั้นรบกวนการทำนาย

Importance อธิบายการพึ่งพาข้อมูลของ **โมเดลและชุดข้อมูลที่ตรวจ** ไม่ได้พิสูจน์เหตุและผล

**ในบทนี้** เราเลือกโมเดลด้วย CV แล้ววัด permutation importance บน test เพื่ออธิบายผลของโมเดลที่เลือก

**ถ้าจะตัดคอลัมน์ออก** ให้ลองฝึกโมเดลด้วยชุดคอลัมน์ใหม่ แล้วเปรียบเทียบด้วย CV บนชุดฝึก หากใช้ผลบน test มาช่วยตัดสินใจแล้ว ต้องใช้ข้อมูลทดสอบชุดใหม่เพื่อประเมินผลสุดท้าย

## ลงมือทำ

สร้าง Notebook ใหม่แล้วรัน **Cell 1–6 ตามลำดับ** หรือเปิด [Notebook ของบทนี้](lesson.ipynb) แต่ละ cell มีผลลัพธ์ให้เปิดเทียบด้านล่าง

<!-- CODE:CELLS -->

<!-- CODE:START -->
### Cell 1 — เตรียมข้อมูลและกันชุดทดสอบ

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=800, n_features=10, n_informative=4, n_redundant=2,
    flip_y=0.08, random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Train counts [class 0, class 1]:", np.bincount(y_train))
```

<details>
<summary>ดูผลลัพธ์ Cell 1</summary>

```text
Train: (600, 10) Test: (200, 10)
Train counts [class 0, class 1]: [303 297]
```

มีชุดฝึก 600 แถวและชุดทดสอบ 200 แถว แต่ละแถวมี features 10 ค่า

</details>

**อ่านโค้ด**

- `make_classification` สร้างโจทย์จำแนกคลาสจำลอง: 4 คอลัมน์ใช้สร้างความแตกต่างระหว่างคลาส, 2 คอลัมน์เป็นค่าผสมเชิงเส้นจากสี่คอลัมน์นั้น และอีก 4 คอลัมน์เป็นค่าสุ่มที่ไม่ใช้สร้างคลาส
- คำสั่งสลับลำดับคอลัมน์ให้ด้วย จึงไม่ควรสรุปว่า `feature_0` ถึง `feature_3` เป็นสี่คอลัมน์แรกที่ใช้สร้างคลาส
- `flip_y=0.08` เลือกบางแถวมาสุ่ม label ใหม่ เพื่อจำลอง labels ที่คลาดเคลื่อน<br>สัดส่วนที่เปลี่ยนคลาสจริงอาจต่ำกว่า 8% เพราะสุ่มแล้วอาจได้คลาสเดิม
- `test_size=0.25` กัน 200 แถวไว้ทดสอบ; อีก 600 แถวใช้ทำ CV และฝึกโมเดลที่เลือก

### Cell 2 — เตรียมต้นไม้ตื้น ต้นไม้ลึก และ Random Forest

```python
models = {
    "shallow_tree": DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42),
    "deep_tree": DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42),
    "forest": RandomForestClassifier(
        n_estimators=120, criterion="gini", min_samples_leaf=2,
        max_features="sqrt", bootstrap=True, random_state=42, n_jobs=1,
    ),
}
print("Prepared models:", list(models))
```

<details>
<summary>ดูผลลัพธ์ Cell 2</summary>

```text
Prepared models: ['shallow_tree', 'deep_tree', 'forest']
```

ขั้นนี้สร้างตัวเลือกสามแบบ ยังไม่ได้ fit จึงยังไม่มีคะแนนประเมิน

</details>

**อ่านโค้ด**

- `criterion="gini"` ให้ต้นไม้เลือกเงื่อนไขด้วย Gini ตามตัวอย่างก่อนเริ่มโค้ด
- `max_depth=3` ให้เดินจากรากถึงใบได้ไม่เกินสามขั้น<br>ส่วน `None` ไม่กำหนดเพดานความลึก แต่ยังหยุดได้เมื่อแบ่งต่อไม่ได้หรือคลาสในจุดนั้นเหมือนกันหมด
- `n_estimators=120` คือจำนวนต้นไม้ใน forest; `min_samples_leaf=2` กำหนดจำนวนแถวขั้นต่ำในแต่ละใบ
- `bootstrap=True` สุ่มแถวแบบคืนกลับก่อนฝึกแต่ละต้น<br>ส่วน `max_features="sqrt"` กำหนดจำนวนคอลัมน์ที่สุ่มมาพิจารณาในแต่ละจุดแบ่ง<br>เมื่อมี 10 features จะเริ่มพิจารณา `int(sqrt(10)) = 3` คอลัมน์ แล้วเลือกเงื่อนไขที่ดีที่สุดจากคอลัมน์เหล่านั้น
- `random_state=42` ช่วยให้ทดลองซ้ำได้; `n_jobs=1` ให้ forest ประมวลผลทีละงาน

<details>
<summary>จำนวน features และจำนวนแถวใน Random Forest</summary>

หากคอลัมน์ที่สุ่มมายังหาเงื่อนไขแบ่งที่ใช้ได้ไม่พบ scikit-learn อาจตรวจเพิ่มเกิน `max_features` ได้

`min_samples_leaf` ตรวจจำนวนแถวฝึกที่ต่างกันในใบ<br>ส่วนการนับสัดส่วนคลาสและ Gini คำนึงถึงจำนวนครั้งที่แต่ละแถวถูกสุ่มซ้ำด้วย

ในบทนี้ไม่ได้กำหนด `class_weight` หรือ `sample_weight` เพิ่ม

</details>

### Cell 3 — เตรียม CV ห้ารอบบนชุดฝึก

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(cv.split(X_train, y_train))
for fold, (fit_idx, valid_idx) in enumerate(folds, start=1):
    print(f"Fold {fold}: fit={len(fit_idx)} rows, validation={len(valid_idx)} rows")
```

<details>
<summary>ดูผลลัพธ์ Cell 3</summary>

```text
Fold 1: fit=480 rows, validation=120 rows
Fold 2: fit=480 rows, validation=120 rows
Fold 3: fit=480 rows, validation=120 rows
Fold 4: fit=480 rows, validation=120 rows
Fold 5: fit=480 rows, validation=120 rows
```

แต่ละรอบใช้ 480 แถวฝึก และอีก 120 แถวตรวจผล ส่วน test 200 แถวยังแยกไว้

</details>

**อ่านโค้ด**

- ใช้ `StratifiedKFold` เหมือน EP8 เพื่อรักษาสัดส่วนคลาสในแต่ละ fold
- `folds` เก็บตำแหน่งแถวไว้ให้ทั้งสามโมเดลใช้การแบ่งเดียวกัน จึงเปรียบเทียบจากข้อมูลชุดเดียวกันในแต่ละรอบ

### Cell 4 — เปรียบเทียบคะแนน Train กับ CV

```python
scores = {}
cv_by_fold = {}
rows = []
for name, candidate in models.items():
    result = cross_validate(
        candidate, X_train, y_train, cv=folds,
        scoring="accuracy", return_train_score=True,
    )
    train_mean = result["train_score"].mean()
    cv_mean = result["test_score"].mean()
    scores[name] = cv_mean
    cv_by_fold[name] = result["test_score"]
    rows.append({
        "model": name, "train_accuracy": train_mean,
        "cv_accuracy": cv_mean, "cv_std": result["test_score"].std(),
        "train_cv_gap": train_mean - cv_mean,
    })

fold_table = pd.DataFrame(cv_by_fold, index=range(1, 6))
fold_table.index.name = "Fold"
summary = pd.DataFrame(rows).set_index("model")
print("Validation accuracy by fold:")
print(fold_table.round(3).to_string())
print("\nMean scores and train-CV gap:")
print(summary.round(3).to_string())
```

<details>
<summary>ดูผลลัพธ์ Cell 4</summary>

```text
Validation accuracy by fold:
      shallow_tree  deep_tree  forest
Fold
1            0.792      0.750   0.792
2            0.775      0.717   0.875
3            0.733      0.742   0.800
4            0.817      0.783   0.817
5            0.758      0.692   0.792

Mean scores and train-CV gap:
              train_accuracy  cv_accuracy  cv_std  train_cv_gap
model
shallow_tree           0.832        0.775   0.028         0.057
deep_tree              1.000        0.737   0.031         0.263
forest                 0.989        0.815   0.031         0.174
```

ต้นไม้ลึกได้ train 1.000 แต่ CV ประมาณ 0.737 จึงมีสัญญาณ overfitting ชัดเจน ส่วน forest ได้ CV สูงสุดในสามตัวเลือก

</details>

**อ่านโค้ด**

- EP8 ใช้ `cross_val_score` เพื่อเก็บคะแนน validation; บทนี้ใช้ `cross_validate(..., return_train_score=True)` เพื่อเก็บคะแนน train เพิ่มด้วย
- แต่ละรอบฝึก **สำเนาโมเดลใหม่** บน 480 แถว แล้ววัดทั้ง train 480 แถวและ validation 120 แถว
- `result["test_score"]` เป็นชื่อ key ของ scikit-learn; ในคำสั่งนี้หมายถึง **คะแนน validation ของแต่ละ fold** ไม่ใช่คะแนนจาก `X_test`
- `train_cv_gap` คือค่าเฉลี่ย train ลบค่าเฉลี่ย CV; ช่องว่างมากเป็นสัญญาณให้ตรวจ overfitting แต่การเลือกโมเดลใช้ **CV accuracy สูงสุด** ไม่ใช่ช่องว่างน้อยที่สุด
- `cv_std` บอกการกระจายของคะแนน validation ห้ารอบ ไม่ใช่ช่วงความเชื่อมั่น

### Cell 5 — ฝึกโมเดลที่เลือกและประเมินบน Test

```python
chosen = max(scores, key=scores.get)
model = models[chosen]
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Selected:", chosen)
print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}")
print(f"Correct predictions: {(pred == y_test).sum()}/{len(y_test)}")
```

<details>
<summary>ดูผลลัพธ์ Cell 5</summary>

```text
Selected: forest
Test accuracy: 0.820
Correct predictions: 164/200
```

</details>

**อ่านโค้ด**

- `max(scores, key=scores.get)` เลือกชื่อโมเดลจาก CV โดยยังไม่ใช้ผลจาก test
- CV ฝึกสำเนาสำหรับตรวจคะแนน ตัวโมเดลใน `models` จึงยังไม่ได้ fit; เมื่อเลือกแล้วต้องฝึกด้วย train ครบ 600 แถว
- `predict(X_test)` ทำนาย 200 แถวที่กันไว้ แล้วใช้ `y_test` ตรวจว่าทายถูกกี่แถว

### Cell 6 — ตรวจการพึ่งพา Features ด้วย Permutation importance

```python
importance = permutation_importance(
    model, X_test, y_test, scoring="accuracy", n_repeats=8, random_state=42,
)
order = np.argsort(importance.importances_mean)[::-1][:5]
for i in order:
    print(
        f"feature_{i}: accuracy drop={importance.importances_mean[i]:.3f}"
        f" +/- {importance.importances_std[i]:.3f}"
    )

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.barh(
    [f"feature_{i}" for i in order], importance.importances_mean[order],
    xerr=importance.importances_std[order], color="tab:blue", capsize=4,
)
ax.invert_yaxis()
ax.axvline(0, color="black", linewidth=1)
ax.set(xlabel="Mean decrease in accuracy", title="Permutation importance on test")
fig.tight_layout()
out = Path("outputs/09-trees-and-forests")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "permutation-importance.png", dpi=150)
plt.show()
print("Saved:", (out / "permutation-importance.png").resolve())
```

<details>
<summary>ดูผลลัพธ์ Cell 6</summary>

```text
feature_1: accuracy drop=0.149 +/- 0.019
feature_9: accuracy drop=0.074 +/- 0.022
feature_8: accuracy drop=0.058 +/- 0.015
feature_0: accuracy drop=0.015 +/- 0.010
feature_7: accuracy drop=0.015 +/- 0.007
Saved: <โฟลเดอร์ที่ Notebook ทำงาน>/outputs/09-trees-and-forests/permutation-importance.png
```

![กราฟจาก Cell 6 แสดงค่าเฉลี่ย accuracy ที่ลดลงเมื่อสลับแต่ละคอลัมน์ พร้อมส่วนเบี่ยงเบนมาตรฐานจากการสลับแปดรอบ](../../assets/figures/09-trees-and-forests-importance-output.png)

`feature_1` มีค่าเฉลี่ย accuracy drop ประมาณ 0.149 หรือ **14.9 จุดเปอร์เซ็นต์** จึงเป็นคอลัมน์ที่โมเดลนี้พึ่งพามากที่สุดจากผลที่ตรวจ

</details>

**อ่านโค้ด**

- `permutation_importance` ใช้โมเดลที่ฝึกแล้ว สลับค่าทีละคอลัมน์แล้วทำนายใหม่ โดยคอลัมน์อื่นและ labels อยู่ตามแถวเดิม **ไม่มีการ fit ซ้ำ**
- โมเดลวัด Accuracy จาก `X_test` เดิมเป็นคะแนนตั้งต้น จากนั้นตรวจครบทั้ง 10 features ทีละคอลัมน์ โดย `n_repeats=8` ให้สุ่มสลับคอลัมน์ที่กำลังตรวจ 8 ครั้ง แล้วเฉลี่ยผลต่าง `Accuracy ตั้งต้น − Accuracy หลังสลับ` เป็น `importances_mean` ของคอลัมน์นั้น
- ก่อนตรวจคอลัมน์ถัดไป ใช้ข้อมูลจาก `X_test` เดิมอีกครั้ง ส่วน `y_test` อยู่ตามลำดับแถวเดิมตลอดทั้ง 80 ครั้ง
- `importances_std` คือส่วนเบี่ยงเบนมาตรฐานของผลต่างแปดรอบ แสดงด้วยเส้นแนวนอนสีดำที่ปลายแท่ง<br>ความยาวแท่งบอกค่าเฉลี่ย ส่วนเส้นดำบอกการกระจาย ไม่ใช่ช่วงความเชื่อมั่น
- `np.argsort(...)[::-1][:5]` เรียงตำแหน่งคอลัมน์ตาม importance จากมากไปน้อย แล้วเลือก 5 อันดับแรกจากทั้ง 10 คอลัมน์มาพิมพ์และวาดกราฟ
- `Saved:` แสดงตำแหน่งเต็มของภาพ<br>หากเปิด Notebook ใน `practics` จะบันทึกที่ `practics/outputs/09-trees-and-forests/permutation-importance.png`
<!-- CODE:END -->

## แบบฝึกท้ายบท

**1. ต้นไม้ได้ train accuracy เท่ากับ 1.000 ควรเลือกทันทีหรือไม่?**

<details>
<summary>ดูเฉลย</summary>

ยังเลือกไม่ได้ ต้องดู CV บนข้อมูลที่ไม่ได้ใช้ fit ในแต่ละรอบด้วย ต้นไม้ลึกในบทได้ CV ต่ำกว่า forest แม้ train จะทายถูกทั้งหมด

</details>

**2. ถ้าเพิ่ม `n_estimators` จาก 120 เป็น 200 ต้นไม้แต่ละต้นจะลึกขึ้นหรือไม่?**

<details>
<summary>ดูเฉลย</summary>

ไม่ได้เพิ่มความลึกโดยตรง ค่านี้เพิ่มจำนวนต้นไม้ ส่วนความลึกควบคุมด้วย `max_depth` และเงื่อนไขหยุดอื่น ๆ เช่น `min_samples_leaf`

</details>

**3. วางแผนเทียบ `min_samples_leaf=1, 5, 20` โดยไม่ใช้ test เลือกค่า**

<details>
<summary>ดูแนวคำตอบ</summary>

สร้างตัวเลือกโดยคงค่าอื่นเหมือนกัน แล้วใช้ fold เดิมบน train เปรียบเทียบ CV accuracy เฉลี่ย

เมื่อเพิ่มขั้นต่ำของใบ อาจลด overfitting; ถ้ามากเกินไป อาจเรียนรูปแบบได้ไม่พอ<br>หากตรวจ test ของบทนี้ไปแล้ว ให้ทดลองต่อโดยใช้ CV และไม่อ้างคะแนน test เดิมเป็นการประเมินชุดที่ยังไม่เคยใช้

</details>

**4. คอลัมน์ที่ importance ใกล้ศูนย์ลบทิ้งได้ทันทีหรือไม่?**

<details>
<summary>ดูเฉลย</summary>

ยังสรุปไม่ได้ เพราะอาจมีคอลัมน์อื่นให้ข้อมูลแทนกันได้ หากต้องการตัดคอลัมน์ ให้ตรวจผลของชุด features ใหม่ด้วย validation หรือ CV

</details>

## อ้างอิง

- [scikit-learn: Decision Trees และเกณฑ์ Gini](https://scikit-learn.org/1.7/modules/tree.html)
- [scikit-learn: DecisionTreeClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [scikit-learn: RandomForestClassifier และการเฉลี่ยความน่าจะเป็น](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [scikit-learn: Random Forests และการสุ่ม](https://scikit-learn.org/1.7/modules/ensemble.html#forest)
- [scikit-learn: make_classification](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.make_classification.html)
- [scikit-learn: cross_validate และ return_train_score](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.cross_validate.html)
- [scikit-learn: Permutation importance และข้อจำกัด](https://scikit-learn.org/1.7/modules/permutation_importance.html)
