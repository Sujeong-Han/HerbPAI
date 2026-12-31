# HerbPAI 추가 학습 가이드 (fine-tuning)

> 추가 학습이 필요한지 판단하려면 [새로운 표본 컬렉션에 HerbPAI 적용하기](NEW_DATA_KO.md)를 먼저 참고하세요. 용어 설명도 그 문서에 있습니다.

새로운 컬렉션에서 같은 검출 오류가 반복되면, 잘못된 경계 상자(bounding box)를 수정하여 모델을 추가로 학습시킬 수 있습니다. 프로그래밍 지식은 필요하지 않으며, 모든 과정은 다음 명령으로 시작합니다.

```bash
python finetune.py
```

실행하면 메뉴가 나타나 다음 작업을 안내합니다. 작업을 중단해도 다시 실행하면 이어서 진행할 수 있습니다.

| 단계 | 내용 | 필요한 환경 |
|---|---|---|
| 1 | 이미지를 추가하면 모델이 경계 상자를 자동으로 표시합니다 | 일반 노트북 |
| 2 | 잘못된 경계 상자를 사용자가 수정합니다 | 일반 노트북 |
| 3 | 모델을 추가로 학습시키고 전후 성능을 비교합니다 | NVIDIA GPU 권장 (CPU도 가능하지만 느림) |

## 시작하기 전에

**학습용 이미지를 한 폴더에 모읍니다.** HerbPAI로 처리한 결과물이 아니라 **원본 이미지**를 사용해야 합니다. 정해진 수량은 없지만, 반복되는 오류의 유형이 고르게 포함되어야 합니다. 최소 5장이 필요하며, 이미지가 많을수록 평가 결과의 신뢰도가 높아집니다.

**필요한 프로그램을 설치합니다 (최초 1회).** [매뉴얼](MANUAL_EN.md)대로 HerbPAI를 설치한 뒤, HerbPAI 폴더에서 실행합니다.

```bash
conda activate herbpai
git pull
git lfs pull
pip install -r requirements.txt
```

경계 상자를 수정하는 프로그램인 LabelImg는 별도로 설치합니다.

```bash
conda create -n labelimg python=3.9 -y
conda activate labelimg
pip install labelImg
conda activate herbpai
```

## 1단계. 이미지 추가와 자동 라벨링

```bash
python finetune.py
```

이미지 폴더를 묻는 메시지가 나오면 **폴더를 터미널 창으로 끌어다 놓고** Enter를 누릅니다. 모델이 표시한 경계 상자는 `my_data` 폴더에 저장됩니다. 원본 이미지는 변경되지 않습니다.

완료되면 다음 메뉴가 나타납니다.

```
40 images in .../my_data
0 of them have corrected boxes

  1  Add more images                              이미지 추가
  2  Correct the boxes in LabelImg                경계 상자 수정
  3  Train and compare (a GPU is recommended)     학습과 전후 비교
  4  Add a new name (for objects that ...)        새 클래스 추가
  q  Quit                                         종료
```

## 2단계. 경계 상자 수정

메뉴에서 **2**를 선택하면 LabelImg가 열립니다. 아래 그림은 수정 전후의 예입니다.

![모델이 표시한 경계 상자와 수정한 경계 상자](images/finetune_labels.webp)

왼쪽 그림에서는 배경의 격자무늬가 자(`Ruler`)와 컬러 차트(`Color_palette`)로 잘못 검출되었습니다. 오른쪽 그림에서는 이 경계 상자를 삭제하고, 컬러 차트의 경계 상자를 실제 크기에 맞게 다시 표시했습니다.

| 작업 | 조작 방법 |
|---|---|
| 잘못된 경계 상자 삭제 | 경계 상자를 클릭하고 `Delete` |
| 크기나 위치 조정 | 경계 상자나 모서리를 끌기 |
| **누락된 경계 상자 추가** | `W`를 누르고 끌어서 그린 뒤 클래스 선택 |
| 잘못된 클래스 변경 | 경계 상자를 클릭하고 `Ctrl+E` (Mac은 `Cmd+E`) |
| 저장 | `Ctrl+S` (Mac은 `Cmd+S`) |
| 다음 / 이전 이미지로 이동 | `D` / `A` |

다음 사항에 유의합니다.

- **누락된 경계 상자도 추가해야 합니다.** 표시하지 않은 요소는 배경으로 학습됩니다.
- 이미지를 수정할 때마다 저장합니다.
- 왼쪽의 저장 형식이 `YOLO`인지 확인합니다.
- 클래스는 목록에서 선택합니다. 해당하는 클래스가 없으면 메뉴 4에서 [새 클래스를 추가](NEW_DATA_KO.md#44-새-클래스-추가)합니다.

수정이 끝나면 LabelImg를 닫습니다. 메뉴의 `corrected boxes` 숫자가 늘었는지 확인하여 저장 여부를 점검합니다.

## 3단계. 추가 학습과 성능 비교

NVIDIA GPU가 있는 환경을 권장합니다. 사용 중인 컴퓨터에 GPU가 없다면 `my_data` 폴더를 GPU 컴퓨터의 HerbPAI 폴더 안에 복사하고, 그곳에서 `python finetune.py`를 실행합니다. 이미지가 10장 안팎이면 CPU로도 학습할 수 있습니다. 자세한 내용은 [CPU와 GPU](NEW_DATA_KO.md#5-cpu와-gpu)를 참고하세요.

메뉴에서 **3**을 선택하고, 모든 이미지를 검수했다면 `y`를 입력합니다. GPU가 없으면 CPU로 학습할지 확인하는 메시지가 나타납니다. 학습이 끝나면 학습 전후의 성능 점수가 표시됩니다.

| 메시지 | 의미와 권장 조치 |
|---|---|
| `scored higher overall` | 성능이 향상되었습니다. 새 모델의 사용을 검토합니다. |
| `scored about the same` | 성능 차이가 거의 없습니다. 기존 모델을 계속 사용하거나 학습용 이미지를 추가합니다. |
| `scored lower` | 성능이 저하되었습니다. 기존 모델을 사용합니다. |

성능 점수(`mAP50-95`)는 0에서 1 사이의 값이며, 높을수록 검출이 정확함을 뜻합니다. 점수는 학습에 사용하지 않은 이미지 20%로 산출합니다. 이미지가 적으면 점수가 우연히 달라질 수 있으므로 결과 이미지도 육안으로 확인해야 합니다.

## 새 모델 사용

```bash
python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source my_images --name result
```

`my_images`에는 처리할 이미지 폴더를 지정합니다. 성능 점수는 `my_data/runs/finetune/comparison.csv`에 저장됩니다. 학습을 다시 실행하면 결과가 `finetune2`, `finetune3` 폴더에 저장됩니다.

## 문제 해결

| 메시지나 증상 | 해결 방법 |
|---|---|
| `only a Git LFS pointer` | `git lfs install` 후 `git lfs pull`을 실행합니다. |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"`을 실행합니다. |
| `LabelImg is not installed yet` | 위의 LabelImg 설치 명령을 실행합니다. |
| `This computer has no screen` | 서버에서는 LabelImg를 열 수 없습니다. `my_data`를 개인 컴퓨터로 복사하여 수정한 뒤 다시 서버로 옮깁니다. |
| `No NVIDIA GPU found` | `my_data`를 GPU 컴퓨터로 옮겨 3단계를 실행합니다. CPU로 하려면 명령 끝에 `--device cpu --batch-size 2`를 붙입니다. |
| `CUDA out of memory` | `python finetune.py train --data my_data --batch-size 2`를 실행합니다. |
| `No label file has been changed` | 수정한 내용이 저장되지 않았습니다. 2단계에서 저장했는지 확인합니다. |
| `no longer matches the model` | 클래스 목록의 순서가 바뀌었습니다. 메뉴 2에서 LabelImg를 열었는지 확인하고, 이미 저장한 경계 상자의 클래스도 다시 확인합니다. |
| `is not used in any training image` | 학습용 이미지 중에 새 클래스가 지정된 것이 없습니다. 해당 요소가 포함된 이미지를 추가하고 경계 상자를 표시합니다. |
| 성능이 향상되지 않음 | 수정한 이미지를 추가하거나 `python finetune.py train --data my_data --train-all`을 실행합니다. |

## 추가 정보

메뉴 대신 각 명령을 직접 실행할 수도 있습니다. 전체 옵션은 `python finetune.py train -h`로 확인합니다.

```bash
python finetune.py prelabel --source my_images --data my_data
labelImg my_data/images my_data/classes.txt my_data/labels
python finetune.py train --data my_data
```

- 이미지는 학습 60%, 검증 20%, 시험 20%로 나뉘고 `split.json`에 저장됩니다. 다시 학습해도 시험 이미지는 바뀌지 않으며, 이후에 추가한 이미지는 학습에만 사용됩니다.
- LabelImg 대신 다른 라벨링 프로그램을 사용할 수 있습니다. 이 경우 YOLO 형식으로 저장하고, 클래스 순서를 `my_data/classes.txt`와 동일하게 유지해야 합니다. 웹 서비스를 사용할 때는 이미지가 외부에 공개되지 않는지 먼저 확인합니다.
