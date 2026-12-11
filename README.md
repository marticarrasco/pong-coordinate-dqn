# Coordinate-based deep Q-learning in Pong

This research project asks how well a neural action-value function can control a paddle using six physical coordinates and sparse scoring rewards. It includes a custom fixed-step simulator, a PyTorch DQN, scripted baselines, trained weights, replication data and a LaTeX report.

[Jugar a Pong](https://pong.mcdev.es) · [Repositorio público en GitHub](https://github.com/marticarrasco/pong-coordinate-dqn)

![Previsualización vectorial de la interfaz web actual](docs/pong-browser-preview.svg)

[Artículo en castellano (PDF)](paper/main.pdf) · [Frozen protocol](PROTOCOL.md) · [Training and evaluation ledger](results/runs/main-ledger.json)

## Main result

Over five training seeds, vanilla DQN won **66.4%** of held-out points (sample SD 4.2 percentage points). Reactive tracking won 58 of 100, conceded none and timed out 42 times. Random play won 14. Restricting replay to the 64 most recent transitions gave the lowest condition mean, 46.8%, with the largest seed spread. The target-network and exploration comparisons, per-seed scores and timeout accounting appear in the report and [analysis tables](results/analysis).

## Install on Windows

Run these commands in PowerShell from the repository root. The recorded experiments used Python 3.12.10 and single-threaded CPU PyTorch. The isolated environment can run the demo if the Python installation includes Tk.

```powershell
py -3.12 -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
& $p -m pip install -r requirements-windows-cpu.txt
& $p -m pip install -e .
& $p -m pong_rl --help
```

On other platforms, install a compatible CPU build of PyTorch and run `python -m pip install -e .` in a virtual environment. The remaining commands use `python` for that environment's interpreter. In PowerShell, `& $p` uses the interpreter defined above.

## Play or watch

```text
python -m pong_rl demo results/runs/main-vanilla-101/policy.npz
python -m pong_rl demo results/runs/main-vanilla-101/policy.npz --mode watch
```

Para jugar desde el navegador contra cualquiera de las políticas entrenadas:

```powershell
.\.venv\Scripts\python.exe -m pong_rl web
```

Abre <http://127.0.0.1:8000>. Usa la ruta completa al Python del entorno para que Windows no elija otro intérprete. La partida empieza al cargar el modelo. El selector muestra la condición y semilla de las 20 políticas principales. La interfaz web es de alto contraste, monocroma y sin paneles superpuestos; la pista ocupa todo el espacio disponible. Usa **↑/↓** o **W/S** para mover tu pala: avanza `0.09` por paso frente a `0.075` de la política. El juego va a 15 pasos de simulación por segundo, con interpolación visual para suavizar el movimiento sin alterar la dinámica de entrenamiento. **PAUSA** detiene la partida y **REINICIAR** pone el marcador a cero. El servidor sólo escucha en este equipo de forma predeterminada. Si tus ejecuciones están en otra carpeta, indica `--models RUTA`; también puedes cambiar puerto con `--port 8080`. `--host` permite elegir otra interfaz de red.

El proyecto exporta una web estática; la inferencia DQN y el juego se ejecutan en el navegador. El exportador sólo necesita NumPy. Los archivos generados van a `dist/` y contienen HTML, CSS, JavaScript y las 20 políticas principales en JSON.

### Vercel

Para conectar este repositorio en Vercel, selecciona **Other** como preset, deja el directorio raíz en `./` y configura:

| Ajuste | Valor |
| --- | --- |
| Install Command | `python -m venv .venv && .venv/bin/python -m pip install --no-deps numpy` |
| Build Command | `PYTHONPATH=src .venv/bin/python scripts/build_site.py --out dist` |
| Output Directory | `dist` |

La instalación directa con `pip` en el Python del sistema falla en la imagen de Vercel porque está gestionada externamente (PEP 668); crear `.venv` evita modificar ese entorno. La configuración aún necesita una compilación correcta para considerarse verificada.

### Cloudflare Pages

Configura la rama `main`, el comando siguiente y `dist` como directorio de salida. Añade `PIP_NO_DEPS=1` a las variables de entorno de compilación para que la detección del paquete no instale Torch ni bibliotecas CUDA, que no se usan al exportar el sitio. `.python-version` fija Python 3.13.3 para usar la versión disponible en la imagen de Pages.

```sh
python -m pip install numpy && PYTHONPATH=src python scripts/build_site.py --out dist
```

No requiere funciones ni servidor en producción. Al modificar el juego o las políticas, basta con enviar el cambio a `main`; el proveedor conectado vuelve a construirlo automáticamente.

The desktop demo controls the blue left paddle. Move the gold right paddle with **Up/Down** or **W/S**. **Space** pauses or resumes and **Esc** closes the window. Watch mode uses the experimental right-hand tracker. The score persists across points and a timeout awards neither side a point. Seed 101 was selected for the demo before held-out evaluation. Its original animation is kept at [results/demo.gif](results/demo.gif); it shows the Tk desktop demo, not the current browser interface.

## Reproduce the experiments

```text
python -m unittest discover -s tests -v
python scripts/benchmark.py
python -m pong_rl train configs/smoke.json results/reproduction/smoke-17
python scripts/study.py configs/pilot.json --root results/reproduction
python scripts/study.py configs/main.json --root results/reproduction
python scripts/analyze.py --root results/reproduction --out results/reproduction/analysis --paper results/reproduction/figures
python scripts/tables.py --root results/reproduction --out results/reproduction/analysis --paper results/reproduction/figures
python scripts/checkpoint_audit.py configs/main.json --root results/reproduction
```

The original records are under `results/runs`. New single-run commands require a fresh destination. The matrix runner checks completed training configurations and policy hashes, then skips finished cells and resumes partial training. The driver locks each matrix destination. When a point evaluation is interrupted, the driver preserves that attempt under `attempts/` and repeats its fixed seed schedule. A partial training run with a verified checkpoint resumes in place. Use the same software stack for exact recovery. Run times and run metadata vary across repetitions.

To resume a single interrupted training run from its last verified local checkpoint, use its saved configuration and original directory.

```text
python -m pong_rl train results/reproduction/smoke-17/config.yaml results/reproduction/smoke-17 --resume
```

Full-state `recovery-0.pt` and `recovery-1.pt` files are ignored by Git. Transfer the run directory, including these files, for mid-run recovery on another machine. Only load trusted local recovery files. The compact `policy.npz` files are versioned, contain only weights and are sufficient for playing or scoring a trained policy.

## Evaluate and rebuild

```text
python -m pong_rl evaluate results/runs/main-vanilla-101/policy.npz results/reproduction/demo-test --seed 90000 --points 100
python -m pong_rl evaluate reactive results/reproduction/reactive-test --seed 90000 --points 100
python scripts/analyze.py
python scripts/tables.py
```

The two analysis commands rebuild the canonical tables and figures from the original point-level CSVs. The analysis checks configuration equality, evaluation seed order, denominator counts, final-policy hashes and summary agreement. From `paper/`, build with `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`.

## Repository map

| Path | Contents |
| --- | --- |
| [src/pong_rl](src/pong_rl) | Simulator, evaluation, learning, checkpoint storage and playable display |
| [tests](tests) | Dynamics, mathematical identities, training, recovery and demo checks |
| [configs](configs) | Smoke, pilot and frozen main designs |
| [results/runs](results/runs) | Per-point outcomes, runtime manifests, rolling logs and inference weights |
| [results/analysis](results/analysis) | Per-seed and condition tables, figure files and source digests |
| [paper](paper) | Manuscript source, bibliography, PDF and vector exhibits |
| [logs](logs) | Execution, installation, test and build evidence |

## Continuación matemática: viabilidad defensiva

El capítulo 9 del [artículo](paper/main.pdf) demuestra un criterio para saber si una decisión aún permite devolver el siguiente tiro. La intervención corrige una propuesta de la red solo si hace inevitable encajar antes del límite. Con los cinco modelos originales y 200 saques nuevos, 55 de 88 derrotas se convirtieron en victorias y 33 llegaron al límite. Los otros 912 pares modelo–saque siguieron la trayectoria original. El filtro utiliza conocimiento exacto de la física.

[Protocolo previo](DEFENSA.md) · [Implementación](src/pong_rl/viability.py) · [Resultados emparejados](results/defensa/test/comparison.json) · [Verificación](logs/defensa-verificacion.txt)

Desde la raíz, con el intérprete del proyecto, se puede repetir la comparación en un directorio nuevo y regenerar sus dos elementos gráficos:

```text
python scripts/defensa.py --pilot --out tmp/defensa-nueva
python scripts/defensa.py --out tmp/defensa-nueva
python scripts/figuras_defensa.py --data tmp/defensa-nueva/test --paper tmp/defensa-nueva/figuras
```

El directorio de cada condición contiene los resultados por saque, los eventos de pérdida de viabilidad y el identificador de los pesos. Si se interrumpe una celda, conserva el intento y usa otra ruta de salida para repetirlo.
