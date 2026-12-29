# HerbPAI를 내 표본 이미지에 맞추기 (fine-tuning)

HerbPAI의 기본 모델이 내 표본관 이미지에서 잘 맞지 않을 때, 이미지 약 100장의 라벨을 직접 고쳐서 모델을 추가로 학습시키는 방법입니다. 코딩은 필요 없고, 아래 명령을 복사해 붙여넣으면 됩니다.

## 먼저 확인하세요

기본 모델로 이미지 20장 정도를 처리해 보세요. 결과가 만족스러우면 fine-tuning은 필요 없습니다.

```bash
python detect_dual.py --weights best.pt --source my_images --name check
```

## 준비물

- **원본 표본 이미지 약 100장.** HerbPAI로 처리한 결과물이 아니라 원본이어야 합니다. 잘못 처리되는 이미지를 골고루 포함하세요.
- **NVIDIA GPU가 있는 컴퓨터.** 3단계(학습)에만 필요합니다. 1~2단계는 일반 노트북에서도 됩니다.
- **HerbPAI 설치.** [매뉴얼](MANUAL_EN.md)대로 설치한 뒤, HerbPAI 폴더에서 다음을 한 번 실행합니다.

```bash
git pull
git lfs pull
pip install -r requirements.txt
```

## 1단계. 자동 라벨 만들기

원본 이미지가 든 폴더 이름을 `my_images` 자리에 넣으세요.

```bash
python finetune.py prelabel --source my_images --data my_data
```

현재 모델이 찾은 박스가 저장됩니다. 원본 폴더는 바뀌지 않습니다.

```
my_data/
├── images/       원본 이미지 사본
├── labels/       고쳐야 할 라벨
├── prelabels/    자동 라벨 원본 보관용 (건드리지 마세요)
└── classes.txt   클래스 12개 목록 (건드리지 마세요)
```

## 2단계. 라벨 고치기

무료 프로그램 **LabelImg**를 기준으로 설명합니다.

**설치 (처음 한 번만).** LabelImg는 최신 Python에서 박스를 그리다 꺼질 수 있어서, HerbPAI와 별도로 Python 3.9 환경에 설치합니다.

```bash
conda create -n labelimg python=3.9 -y
conda activate labelimg
pip install labelImg
```

**실행.** HerbPAI 폴더에서 아래 명령을 그대로 실행하세요. 이미지, 클래스 목록, 라벨 폴더가 한 번에 연결됩니다.

```bash
conda activate labelimg
labelImg my_data/images my_data/classes.txt my_data/labels
```

**수정.** 1단계에서 만든 박스가 이미지 위에 보입니다. 왼쪽 저장 형식 버튼이 `YOLO`인지 확인하고 한 장씩 고칩니다.

- 위치가 틀린 박스는 옮기거나 크기를 조절합니다.
- 잘못 잡힌 박스는 선택해서 지웁니다(`Delete`).
- **빠진 박스는 새로 그립니다**(`W`). 빠진 것을 그대로 두면 모델이 "여기엔 아무것도 없다"고 배웁니다.
- 저장(`Ctrl+S`, Mac은 `Cmd+S`)한 뒤 다음 이미지로 넘어갑니다(`D`). 이전 이미지는 `A`입니다.

모두 고쳤으면 LabelImg를 닫고 HerbPAI 환경으로 돌아옵니다.

```bash
conda activate herbpai
```

클래스 이름은 추가하거나 바꾸지 마세요. HerbPAI는 `Specimen`이라는 이름으로 식물 영역을 찾습니다.

**다른 프로그램을 쓰고 싶다면** YOLO 형식의 사각형 박스로 저장할 수 있으면 됩니다. 클래스 순서를 `my_data/classes.txt`와 똑같이 맞추고, 완성된 `.txt` 파일을 이미지와 같은 이름으로 `my_data/labels`에 넣으세요. 웹 서비스를 쓸 때는 표본 이미지가 외부에 공개되지 않는지 먼저 확인하세요.

## 3단계. 학습하고 비교하기

```bash
python finetune.py train --data my_data
```

이 명령 하나가 아래 과정을 모두 처리합니다.

1. 라벨에 오류가 없는지 검사합니다.
2. 이미지를 학습 60%, 검증 20%, 시험 20%로 나눕니다.
3. 기존 모델의 점수를 잽니다.
4. fine-tuning을 합니다.
5. 새 모델의 점수를 재고 전후를 비교합니다.

시험 이미지는 학습에 쓰지 않습니다. 나눈 결과는 `split.json`에 저장되어 다시 학습할 때도 그대로 쓰입니다. 나중에 추가한 이미지는 학습용으로만 들어갑니다.

## 4단계. 새 모델 쓰기

결과는 `my_data/runs/finetune/`에 저장됩니다. 다시 학습하면 `finetune2`, `finetune3`처럼 새 폴더가 생깁니다.

| 파일 | 내용 |
|---|---|
| `herbpai_finetuned.pt` | 새 모델 |
| `comparison.csv` | 전후 점수 비교 |

`mAP50-95`가 올랐다면 새 모델을 써 보세요. 점수는 0~1이며 높을수록 좋습니다.

```bash
python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source my_images --name result
```

점수가 오르지 않았다면 기존 `best.pt`를 계속 쓰세요. 시험 이미지가 적으면 작은 점수 차이는 우연일 수 있으니, 결과 이미지도 직접 확인하세요.

## 문제가 생기면

| 메시지나 증상 | 해결 방법 |
|---|---|
| `only a Git LFS pointer` | `git lfs install` 후 `git lfs pull`을 실행합니다. |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"`을 실행합니다. |
| `No NVIDIA GPU found` | GPU가 있는 컴퓨터로 `my_data` 폴더를 복사해 3단계를 실행합니다. |
| `CUDA out of memory` | 3단계 명령 끝에 `--batch-size 2`를 붙입니다. |
| `has no label file` | 해당 이미지의 `.txt` 파일이 `my_data/labels`에 있는지 확인합니다. 박스가 없는 이미지도 빈 `.txt`가 필요합니다. |
| `No label file has been changed` | 2단계에서 저장했는지, 저장 위치가 `my_data/labels`인지 확인합니다. |
| `no longer matches the model` | 클래스 순서가 바뀐 상태입니다. 2단계의 실행 명령을 그대로 썼는지 확인하세요. 이미 저장한 박스의 클래스도 다시 확인해야 합니다. |
| 점수가 오르지 않음 | 고친 이미지를 더 넣거나 `--train-all`을 붙여 모델 전체를 학습합니다. |

이미지를 추가하려면 1단계를 다시 실행하세요. 이미 라벨이 있는 이미지는 덮어쓰지 않습니다. 이어서 2단계를 다시 하면 됩니다.
