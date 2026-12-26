# Crimson Eye

![Crimson Eye](media/eye.gif)

A realistic eye drawn with text characters. It follows your cursor or your face, blinks, gets startled and gets angry.

[По-русски](#по-русски)

## Run

You need Python 3.10 or newer.

```bash
git clone https://github.com/vantus0945-ops/crimson-eye.git
cd crimson-eye
pip install -r requirements.txt
python eye.py
```

| Command | What it does |
| --- | --- |
| `python eye.py` | the eye follows the cursor |
| `python eye.py --camera` | the eye follows your face |
| `python eye.py --camera 1` | the same with another camera, if the wrong one turned on |
| `python eye.py --record demo.mp4 --seconds 14` | renders a video without a window |
| `python eye.py --still eye.png` | saves one frame |

Keys, when the window is in front: `q` or `Esc` quits, `space` blinks, `o` overdrive, `g` glitch, `f` full screen.

Move the cursor onto the pupil, or bring your face close to the camera, and the eye goes into overdrive: the pupil shrinks, the vessels swell and throb with a heartbeat.

## Camera and privacy

The camera is off unless you pass `--camera`. Frames are checked for a face in memory and dropped. Nothing is saved or sent, and the program does not use the network.

On a Mac the system asks for camera access for the terminal you run it from. If you refuse, the eye follows the cursor.

## How it works

Everything is in one file, `eye.py`, and is computed with NumPy and OpenCV, without 3D models or pictures.

- **Eyeball.** Each frame shades a sphere with an iris, vessels, a wet edge and lids. The light on the cornea moves less than the iris, as on a real eye.
- **Gaze.** The eye jumps with a small overshoot, trembles slightly and follows moving things with a delay. Big jumps often come with a blink.
- **Text.** The picture is cut into 176 × 72 cells, and each cell gets the character with the closest brightness. Glow, scan lines and colour fringes go on top.

It is written for macOS and Windows and was tested on macOS. On Linux the eye should follow the cursor only while it is over the window.

## Credits

- The look is inspired by a video of an ASCII eye. The code is written from scratch.
- Face detection: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) by Shiqi Yu, MIT License, see `models/LICENSE`.
- Made with the help of Claude.

MIT License.

---

## По-русски

Реалистичный глаз из текстовых символов. Следит за курсором или за твоим лицом, моргает, пугается и злится.

Нужен Python 3.10 или новее.

```bash
git clone https://github.com/vantus0945-ops/crimson-eye.git
cd crimson-eye
pip install -r requirements.txt
python eye.py
```

| Команда | Что делает |
| --- | --- |
| `python eye.py` | глаз следит за курсором |
| `python eye.py --camera` | глаз следит за твоим лицом |
| `python eye.py --camera 1` | то же с другой камерой, если включилась не та |
| `python eye.py --record demo.mp4 --seconds 14` | записывает видео без окна |
| `python eye.py --still eye.png` | сохраняет один кадр |

Клавиши, когда окно впереди: `q` или `Esc` выход, `пробел` моргнуть, `o` ярость, `g` глитч, `f` на весь экран.

Наведи курсор на зрачок или приблизь лицо к камере, и глаз разозлится: зрачок сожмётся, сосуды набухнут и начнут пульсировать.

**Камера** включается только с `--camera`. Кадры проверяются на лицо в памяти и сразу выбрасываются. Ничего не сохраняется и не отправляется, интернет программе не нужен.

Написано для macOS и Windows, проверено на macOS.
