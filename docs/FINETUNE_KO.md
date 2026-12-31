# 내 표본 이미지에 맞게 HerbPAI 학습시키기 (fine-tuning)

> 학습이 필요한지 아직 모르겠다면 [새 표본 이미지가 생겼을 때](NEW_DATA_KO.md)를 먼저 보세요.

HerbPAI가 내 표본 이미지에서 자주 틀린다면, 틀린 박스를 고쳐서 다시 가르칠 수 있습니다. 코딩은 필요 없습니다. **기억할 명령은 하나**입니다.

```bash
python finetune.py
```

실행하면 메뉴가 나오고, 다음에 할 일을 알려줍니다. 중간에 꺼도 다시 실행하면 이어서 할 수 있습니다.

| 순서 | 할 일 | 필요한 컴퓨터 |
|---|---|---|
| 1 | 이미지를 넣으면 모델이 박스를 그립니다 | 일반 노트북 |
| 2 | 틀린 박스를 직접 고칩니다 | 일반 노트북 |
| 3 | 다시 학습시키고 전후 점수를 비교합니다 | NVIDIA GPU 권장 (CPU도 되지만 느림) |

## 시작하기 전에

**학습시킬 이미지를 한 폴더에 모으세요.** HerbPAI로 처리한 결과물이 아니라 **원본**이어야 합니다. 정해진 장수는 없지만, 반복해서 틀리는 모습이 골고루 들어가야 합니다. 최소 5장이 필요하고, 많을수록 점수를 믿을 수 있습니다.

**프로그램을 준비하세요 (처음 한 번만).** [매뉴얼](MANUAL_EN.md)대로 HerbPAI를 설치한 뒤, HerbPAI 폴더에서 실행합니다.

```bash
conda activate herbpai
git pull
git lfs pull
pip install -r requirements.txt
```

박스를 고치는 프로그램 LabelImg는 따로 설치합니다.

```bash
conda create -n labelimg python=3.9 -y
conda activate labelimg
pip install labelImg
conda activate herbpai
```

## 1단계. 이미지 넣기

```bash
python finetune.py
```

이미지 폴더를 물어보면 **폴더를 터미널 창으로 끌어다 놓고** Enter를 누르세요. 모델이 박스를 그려 `my_data` 폴더에 저장합니다. 원본 이미지는 바뀌지 않습니다.

끝나면 이런 메뉴가 나옵니다.

```
40 images in .../my_data
0 of them have corrected boxes

  1  Add more images                              이미지 추가
  2  Correct the boxes in LabelImg                박스 고치기
  3  Train and compare (a GPU is recommended)     학습하고 비교하기
  4  Add a new name (for objects that ...)        새 이름 추가
  q  Quit                                         끝내기
```

## 2단계. 박스 고치기

메뉴에서 **2**를 누르면 LabelImg가 열립니다. 아래 그림처럼 고치면 됩니다.

![모델이 그린 박스와 고친 박스](images/finetune_labels.webp)

왼쪽에서 모델은 배경의 격자무늬를 자(`Ruler`)와 컬러 차트(`Color_palette`)로 잘못 봤습니다. 이런 박스는 지우고, 컬러 차트는 실제 크기에 맞게 다시 그렸습니다.

| 하고 싶은 일 | 방법 |
|---|---|
| 잘못된 박스 지우기 | 박스를 클릭하고 `Delete` |
| 크기나 위치 고치기 | 박스나 모서리를 끌기 |
| **빠진 박스 그리기** | `W`를 누르고 끌어서 그린 뒤 이름 고르기 |
| 틀린 이름 바꾸기 | 박스를 클릭하고 `Ctrl+E` (Mac은 `Cmd+E`) |
| 저장하기 | `Ctrl+S` (Mac은 `Cmd+S`) |
| 다음 / 이전 이미지 | `D` / `A` |

꼭 지켜주세요.

- **빠진 박스도 그려야 합니다.** 그냥 두면 모델이 "여기엔 아무것도 없다"고 배웁니다.
- 이미지를 고칠 때마다 저장하세요.
- 왼쪽의 저장 형식이 `YOLO`인지 확인하세요.
- 이름은 목록에서 고르세요. 맞는 이름이 없으면 메뉴 4번으로 [새 이름을 추가](NEW_DATA_KO.md#맞는-이름이-없다면-새-이름-추가하기)하세요.

다 고쳤으면 LabelImg를 닫습니다. 메뉴의 `corrected boxes` 숫자가 늘었으면 잘 저장된 것입니다.

## 3단계. 학습하고 비교하기

NVIDIA GPU가 있는 컴퓨터를 권합니다. 지금 쓰는 컴퓨터에 없다면 `my_data` 폴더를 GPU 컴퓨터의 HerbPAI 폴더 안에 복사하고, 거기서 `python finetune.py`를 실행하세요. 이미지가 10장 안팎이면 CPU로도 해볼 만합니다. [CPU와 GPU의 차이](NEW_DATA_KO.md#gpu가-꼭-필요한가요)를 참고하세요.

메뉴에서 **3**을 누르고, 모든 이미지를 확인했다면 `y`를 누릅니다. GPU가 없으면 CPU로 학습할지 한 번 더 물어봅니다. 학습이 끝나면 전후 점수가 나옵니다.

| 화면에 나온 말 | 뜻과 할 일 |
|---|---|
| `scored higher overall` | 좋아졌습니다. 새 모델을 써 보세요. |
| `scored about the same` | 비슷합니다. 기존 모델을 계속 쓰거나 이미지를 더 고쳐 넣으세요. |
| `scored lower` | 나빠졌습니다. 기존 모델을 쓰세요. |

점수(`mAP50-95`)는 0~1이고 높을수록 좋습니다. 학습에 쓰지 않은 이미지 20%로 잽니다. 이미지가 적으면 점수가 우연히 달라질 수 있으니 결과 이미지도 직접 보세요.

## 새 모델 쓰기

```bash
python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source my_images --name result
```

`my_images` 자리에 처리할 이미지 폴더를 넣으세요. 점수표는 `my_data/runs/finetune/comparison.csv`에 있습니다. 다시 학습하면 `finetune2`, `finetune3` 폴더가 새로 생깁니다.

## 문제가 생기면

| 메시지나 증상 | 해결 방법 |
|---|---|
| `only a Git LFS pointer` | `git lfs install` 후 `git lfs pull`을 실행합니다. |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"`을 실행합니다. |
| `LabelImg is not installed yet` | 위의 LabelImg 설치 명령을 실행합니다. |
| `This computer has no screen` | 서버에서는 LabelImg를 열 수 없습니다. `my_data`를 내 컴퓨터로 복사해 고친 뒤 다시 옮기세요. |
| `No NVIDIA GPU found` | `my_data`를 GPU 컴퓨터로 옮겨 3단계를 실행합니다. CPU로 하려면 명령 끝에 `--device cpu --batch-size 2`를 붙입니다. |
| `CUDA out of memory` | `python finetune.py train --data my_data --batch-size 2`를 실행합니다. |
| `No label file has been changed` | 고친 내용이 저장되지 않았습니다. 2단계에서 저장했는지 확인하세요. |
| `no longer matches the model` | 이름 목록의 순서가 바뀌었습니다. 메뉴의 2번으로 LabelImg를 열었는지 확인하고, 저장한 박스의 이름도 다시 확인하세요. |
| `is not used in any training image` | 새 이름이 붙은 이미지가 학습용에 없습니다. 그 물건이 나온 이미지를 더 넣고 박스를 그리세요. |
| 점수가 오르지 않음 | 고친 이미지를 더 넣거나 `python finetune.py train --data my_data --train-all`을 실행합니다. |

## 더 알고 싶다면

메뉴 대신 명령을 직접 쓸 수도 있습니다. 옵션은 `python finetune.py train -h`로 볼 수 있습니다.

```bash
python finetune.py prelabel --source my_images --data my_data
labelImg my_data/images my_data/classes.txt my_data/labels
python finetune.py train --data my_data
```

- 이미지는 학습 60%, 검증 20%, 시험 20%로 나뉘고 `split.json`에 저장됩니다. 다시 학습해도 시험 이미지는 바뀌지 않으며, 나중에 넣은 이미지는 학습에만 쓰입니다.
- LabelImg 대신 다른 프로그램을 써도 됩니다. YOLO 형식으로 저장하고, 이름 순서를 `my_data/classes.txt`와 똑같이 맞추세요. 웹 서비스를 쓴다면 이미지가 외부에 공개되지 않는지 먼저 확인하세요.
