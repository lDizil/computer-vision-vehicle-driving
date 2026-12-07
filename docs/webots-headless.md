# Webots без окон на macOS

На Apple Silicon Webots запускаем **не как приложение macOS**, а внутри Linux в выделенной VM Lima/VZ, `video.display: none`, без X11-проброса и без монтирования домашней папки Mac. В контейнере `Xvfb` предоставляет виртуальный экран, Mesa рендерит камеры на CPU. `--batch` сам по себе не скрывает нативное окно; `--no-rendering` не используем как замену проверке RGB. [Инструкция Cyberbotics](https://www.cyberbotics.com/doc/guide/installation-procedure#installing-the-docker-image).

В [официальном релизе R2027a](https://github.com/cyberbotics/webots/releases/expanded_assets/R2027a) Linux-пакет `amd64`. Используем Rosetta библиотеки VZ для процесса контейнера `linux/amd64`, а не нативный `Webots.app` и не Docker Desktop. Конфигурация ограничивает VM двумя CPU и 3 ГиБ. Исходники и образы остаются в одном выбранном временном каталоге. Удалять другие Docker-образы и VM не нужно.

## Воспроизвести проверку камеры без моделей

Из корня репозитория, после установки Lima ≥2 и Rosetta. Не запускайте конфигурацию с рабочим `$LIMA_HOME`.

```sh
export WORK=$(mktemp -d "${TMPDIR:-/tmp}/mv-webots-headless.XXXXXX")
export LIMA_HOME="$WORK/lima" XDG_CACHE_HOME="$WORK/cache"
VM=mv-webots-headless
mkdir -p "$LIMA_HOME" "$XDG_CACHE_HOME"
limactl start --tty=false --name="$VM" tools/webots/headless/lima.yaml
limactl shell "$VM" -- sh -ec 'test -e /proc/sys/fs/binfmt_misc/rosetta; mkdir -p "$HOME/mv-render-probe/output"'

tar -C tools/webots/headless -cf "$WORK/project.tar" Dockerfile project virtual-display.sh
limactl shell "$VM" -- sh -ec 'cd "$HOME/mv-render-probe"; tar -xf -' < "$WORK/project.tar"
curl -fsSL --retry 2 -o "$WORK/webots.deb" \
  https://github.com/cyberbotics/webots/releases/download/R2027a/webots_2027a_amd64.deb
(cd "$WORK"; printf '%s  webots.deb\n' aeffbd9924152f5c18554027d131ba3b7a424e04892adffe8eac29cb1a3646cf | shasum -a 256 -c)
limactl shell "$VM" -- sh -ec 'dd of="$HOME/mv-render-probe/webots_2027a_amd64.deb" status=none' < "$WORK/webots.deb"
limactl shell "$VM" -- sh -ec 'sudo sysctl -w net.ipv4.ip_forward=1; cd "$HOME/mv-render-probe"; sudo timeout 7m nerdctl build --platform linux/amd64 --tag mv-webots-headless:r2027a .'
limactl shell "$VM" -- sh -ec 'cd "$HOME/mv-render-probe"; sudo timeout -k 5s 110s nerdctl run --rm --name mv-webots-render-probe --platform linux/amd64 --network=none --cpus=2 --memory=2200m --shm-size=256m --volume "$PWD/project:/project:rw" --volume "$PWD/output:/output:rw" --volume "$PWD/virtual-display.sh:/virtual-display.sh:ro" --env HOME=/tmp --env USER=webots --env MV_HEADLESS_RECEIPT=/output/render-probe.json mv-webots-headless:r2027a bash /virtual-display.sh bash -ec "glxinfo -B; exec /usr/local/webots/webots --batch --mode=fast --stdout --stderr --port=38125 /project/worlds/render_probe.wbt"'
limactl shell "$VM" -- sh -ec 'sed -n "1,100p" "$HOME/mv-render-probe/output/render-probe.json"' > "$WORK/render-probe.json"
```

На M3 Pro получено 5 из 5 кадров `256×144 BGRA` и пять разных SHA-256 при движении мишени. `glxinfo` зафиксировал Mesa `llvmpipe`, аппаратного ускорения нет. Использовали прямой запуск `Xvfb` с проверкой готовности Unix-сокета: обёртка `xvfb-run` под Rosetta зависала до старта Webots. Подтверждение этой проверки не квалифицирует стек Fast/Slow: для нового Linux-профиля нужны отдельно шесть камер на штатном разрешении, навигация, команды и проверка контрольных сумм модельных весов. Не добавляем результаты Linux к замороженным проездам Darwin и не переносим между ними замеры задержек. Это не стенд CARLA.

## Калибровка шести камер и контроллера

Собираем входной **каталог `rig`**: в `rig/repo` копируем `scripts/webots/world.py`, `scripts/webots/smoke.py`, `scripts/webots/controllers` и `scripts/bench2drive/{carla_wire.py,carla_frame_supervisor.py}` с сохранением путей; в `rig/protos` кладём файлы, проверенные командой `world.py --proto-root … --prepare-assets`; рядом копируем `virtual-display.sh` и `rig-calibration.sh`. Передаём этот каталог в гостевую VM, например через `tar | limactl shell`; не добавляем монтирование домашней папки Mac. Из гостевого каталога, содержащего `rig` и пустой `rig-output`:

```sh
sudo timeout -k 5s 135s nerdctl run --rm --name mv-webots-calibration \
  --platform linux/amd64 --network=none --cpus=2 --memory=2200m --shm-size=256m \
  --volume "$PWD/rig:/rig:ro" --volume "$PWD/rig-output:/output:rw" \
  --env HOME=/tmp --env USER=webots mv-webots-headless:r2027a \
  bash /rig/virtual-display.sh bash /rig/rig-calibration.sh /rig /output
```

После выгрузки результатов остановить только свою VM командой `limactl stop "$VM"` на Mac. Файлы команды, данных и свежие отчёты находятся в каталоге `headless-validation/` локального пакета.

На M3 Pro получили **50** последовательных полных пакетов (шесть `1600×900 BGRA`, GPS, IMU, акселерометр); **49** команд прочитаны обратно, в **48** переходах изменились независимая поза, GPS и изображение. Три мишени фронтальной камеры — до **2,95 px** ошибки проекции. Измерено на скриптовом контроллере, не с Fast или Slow. Качество проезда и выполнение порогов времени не оценивались.

Для запуска с реальными моделями, A/D-пилота и независимой серии: [протокол Linux Webots](webots-linux-study.md).
