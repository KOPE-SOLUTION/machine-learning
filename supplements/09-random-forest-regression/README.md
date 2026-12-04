# EP9 เสริม · Random Forest Regression ทำนายค่าขนส่งอย่างไร?

[บท 9 · Decision Tree และ Random Forest](../../lessons/09-trees-and-forests/README.md) · [เปิด notebook](lesson.ipynb)

ในบท 9 ต้นไม้แต่ละต้นให้สัดส่วนของแต่ละคลาส ส่วนโจทย์นี้ต้องการ **ค่าขนส่งเป็นบาท** เราจึงใช้ `RandomForestRegressor` ซึ่งเรียนจากระยะทางคู่กับค่าขนส่งจริงในชุดฝึก เมื่อตั้งเกณฑ์เป็น `squared_error` ต้นไม้แต่ละต้นจะทำนายด้วย **ค่าเฉลี่ยของค่าขนส่งในใบที่ออเดอร์ใหม่ไปถึง** จากนั้น Forest เฉลี่ยคำทำนายของทุกต้นอีกครั้ง

## ออเดอร์ใหม่อยู่ห่าง 4.5 กม. ควรประมาณค่าขนส่งเท่าไร?

ข้อมูลสมมติมีสี่ออเดอร์ที่ผ่านมา ใช้ **ระยะทาง** เป็น feature และ **ค่าขนส่ง** เป็น target ส่วนรหัส A–D ใช้ตามดูว่าแต่ละต้นสุ่มได้แถวไหน

| ออเดอร์ | ระยะทาง (กม.) | ค่าขนส่ง (บาท) |
|---|---:|---:|
| A | 2 | 40 |
| B | 4 | 60 |
| C | 6 | 80 |
| D | 8 | 120 |

ตอนฝึก ต้นไม้แต่ละต้นสุ่มสี่แถวแบบคืนกลับ จึงเจอออเดอร์เดิมซ้ำได้ เราจำกัดให้แต่ละต้นแบ่งเพียงครั้งเดียว เพื่อให้ตามเส้นทางได้ทั้งต้น

| ต้น | ออเดอร์ที่สุ่มได้ตามลำดับ | เงื่อนไขที่เรียนได้ | ใบซ้าย (ผ่านเงื่อนไข) | ใบขวา |
|---|---|---|---|---|
| 1 | D, B, A, D | ระยะทาง ≤ 6 กม. | B, A | D, D |
| 2 | D, C, D, B | ระยะทาง ≤ 7 กม. | C, B | D, D |

**ทำไมค่าตัดต่างกัน?** ทั้งสองต้นแยกออเดอร์ราคา 120 บาทออกไปทางขวา แต่เห็นระยะทางระหว่างฝึกต่างกัน ต้นแรกวางค่าตัดกึ่งกลางระหว่าง 4 กับ 8 กม. ได้ 6 กม. ส่วนต้นที่สองวางกึ่งกลางระหว่าง 6 กับ 8 กม. ได้ 7 กม. การแยกแบบนี้ทำให้ค่าขนส่งในแต่ละใบใกล้กันขึ้น โดยต้นไม้เลือกจุดแบ่งที่ลดผลรวมความคลาดเคลื่อนกำลังสองภายในใบได้มากที่สุด

## คำนวณด้วยมือก่อนเปิด Jupyter

1. **ต้นที่ 1** · ระยะทาง 4.5 ≤ 6 จึงไปใบซ้าย ใบนี้มี B และ A ค่าขนส่งคือ 60 และ 40 บาท ต้นที่ 1 ทาย `(60 + 40) / 2 = 50 บาท`
2. **ต้นที่ 2** · ระยะทาง 4.5 ≤ 7 จึงไปใบซ้ายเช่นกัน แต่ใบนี้มี C และ B ค่าขนส่งคือ 80 และ 60 บาท ต้นที่ 2 ทาย `(80 + 60) / 2 = 70 บาท`
3. **รวมสองต้น** · ให้น้ำหนักต้นละเท่ากัน ค่าขนส่งที่ Forest ทำนายคือ **`(50 + 70) / 2 = 60 บาท`**

![ออเดอร์ 4.5 กม. ไปถึงใบที่ให้ 50 บาทในต้นแรก และ 70 บาทในต้นที่สอง Forest จึงทำนาย 60 บาท](../../assets/figures/09-extra-forest-shipping.svg)

## รันโค้ดตรวจคำตอบ

เปิด notebook แล้วรันจากบนลงล่าง ตัวอย่างนี้ตรวจด้วย scikit-learn 1.7.1

### Cell 1 · เตรียมข้อมูลสี่แถวและออเดอร์ใหม่

`X` มีหนึ่งคอลัมน์คือระยะทาง ส่วน `y` เก็บค่าขนส่งเรียงตามแถวเดียวกัน เขียน `[[4.5]]` เพื่อส่งออเดอร์ใหม่หนึ่งแถวที่มีหนึ่ง feature

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor

order_ids = np.array(["A", "B", "C", "D"])
X = np.array([[2], [4], [6], [8]])
y = np.array([40, 60, 80, 120])
new_order = np.array([[4.5]])

for order_id, distance, fee in zip(order_ids, X[:, 0], y):
    print(f"{order_id}: {distance} กม. → {fee} บาท")
```

<details>
<summary>ดูผลลัพธ์ Cell 1</summary>

```text
A: 2 กม. → 40 บาท
B: 4 กม. → 60 บาท
C: 6 กม. → 80 บาท
D: 8 กม. → 120 บาท
```

</details>

### Cell 2 · ฝึกสองต้น แล้วเปิดดูแถวที่สุ่มและค่าตัด

`n_estimators=2` กำหนดจำนวนต้น ส่วน `max_depth=1` ให้แต่ละต้นถามได้หนึ่งข้อ เราเลือก `random_state=213` เพื่อให้สุ่มได้แถวตามตัวอย่างข้างบน เมื่อลองรันซ้ำจึงตามรอยได้เหมือนเดิม

หลัง `fit` ให้จับคู่ต้นที่ฝึกแล้วใน `estimators_` กับตำแหน่งแถวที่ต้นนั้นสุ่มได้ใน `estimators_samples_` ส่วน `tree_.threshold[0]` คือค่าตัดที่รากของต้นนั้น

```python
forest = RandomForestRegressor(
    n_estimators=2, max_depth=1, bootstrap=True,
    criterion="squared_error", random_state=213,
)
forest.fit(X, y)

for number, (tree, rows) in enumerate(zip(forest.estimators_, forest.estimators_samples_), start=1):
    sampled_ids = ", ".join(order_ids[rows])
    cutoff = tree.tree_.threshold[0]
    print(f"ต้น {number}: {sampled_ids} | ค่าตัด {cutoff:g} กม.")
```

<details>
<summary>ดูผลลัพธ์ Cell 2</summary>

```text
ต้น 1: D, B, A, D | ค่าตัด 6 กม.
ต้น 2: D, C, D, B | ค่าตัด 7 กม.
```

</details>

### Cell 3 · เทียบคำทำนายรายต้นกับผลของ Forest

ส่งออเดอร์ 4.5 กม. ให้แต่ละต้นด้วย `tree.predict` แล้วเฉลี่ยผลทั้งคู่ด้วย `np.mean` จากนั้นเรียก `forest.predict` เพื่อตรวจว่า Forest ให้ราคาเดียวกับที่เราคำนวณไว้หรือไม่

```python
tree_fees = []
for number, tree in enumerate(forest.estimators_, start=1):
    fee = tree.predict(new_order)[0]
    tree_fees.append(fee)
    print(f"ต้น {number}: {fee:g} บาท")

mean_fee = np.mean(tree_fees)
forest_fee = forest.predict(new_order)[0]
print(f"เฉลี่ยสองต้น: {mean_fee:g} บาท")
print(f"Forest: {forest_fee:g} บาท")
```

<details>
<summary>ดูผลลัพธ์ Cell 3</summary>

```text
ต้น 1: 50 บาท
ต้น 2: 70 บาท
เฉลี่ยสองต้น: 60 บาท
Forest: 60 บาท
```

</details>

ผล 60 บาทยืนยันวิธีรวมคำทำนายของโมเดล ถ้าต้องการรู้ว่าประมาณราคาได้แม่นแค่ไหน ต้องมีออเดอร์ที่กันไว้พร้อมค่าขนส่งจริง แล้ววัดความคลาดเคลื่อน เช่น MAE ตาม [บท 5](../../lessons/05-linear-regression/README.md)

## ลองเปลี่ยนระยะทาง

ถ้าออเดอร์ใหม่อยู่ห่าง **6.5 กม.** ต้นไหนจะเปลี่ยนใบ แล้ว Forest จะทายกี่บาท? ลองคำนวณก่อนเปลี่ยน `new_order` เป็น `np.array([[6.5]])` แล้วรัน Cell 3 อีกครั้ง

<details>
<summary>ดูเฉลย</summary>

ต้นที่ 1 พบว่า 6.5 มากกว่า 6 จึงไปใบขวาที่มี D สองครั้ง ได้ `(120 + 120) / 2 = 120` บาท ต้นที่ 2 พบว่า 6.5 ยังไม่เกิน 7 จึงอยู่ใบซ้ายที่ให้ 70 บาท Forest จึงทาย **95 บาท** จาก `(120 + 70) / 2`

</details>

## อ้างอิง

- [scikit-learn · RandomForestRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [Python Data Science Handbook · Random Forest Regression](https://jakevdp.github.io/PythonDataScienceHandbook/05.08-random-forests.html#Random-Forest-Regression)
