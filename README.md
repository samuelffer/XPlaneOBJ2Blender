# X-Plane OBJ Importer (OBJ8) para Blender

Add-on próprio para importar diretamente no Blender os arquivos `.obj` de aeronaves e cenários do **X-Plane** (formato **OBJ8**, não Wavefront OBJ), sem ModelConverterX e sem conversão intermediária.

O importador abre o `.obj` da X-Plane, seleciona o LOD principal, posiciona as peças animadas na pose estática de aeronave estacionada (trem baixado, portas do trem abertas, amortecedores comprimidos, tampas e superfícies no lugar) e monta a malha com UVs, normais personalizadas e materiais Principled BSDF com as texturas já ligadas. Opcionalmente (**beta**), mantém as peças animadas como uma hierarquia de empties com Actions para pré-visualizar o curso de cada dataref no Blender.

- Versão **0.12.2** para Blender 4.1
- Licença: **GPL-3.0-or-later** (veja `LICENSE`)
- Nenhum código ou binário do ModelConverterX é usado, copiado ou redistribuído. O MCX foi usado apenas como referência externa de comparação durante os testes (escala, coordenadas e a pose modelada das peças estáticas conferem com a conversão dele).

O histórico de versões (release notes) está em `CHANGELOG.md`, no repositório.

## Requisitos

- Blender 4.1, testado na versão 4.1.1.
- Arquivos **X-Plane OBJ8** (cabeçalho `I`/`A`, versão, `OBJ`). Arquivos feitos para X-Plane 11 e 12 são o foco; OBJ8 de X-Plane 9/10 funcionam quando usam comandos compatíveis.
- As texturas referenciadas (`TEXTURE`, `TEXTURE_LIT`, `TEXTURE_NORMAL`/`TEXTURE_MAP`) devem estar nos mesmos caminhos relativos usados pela aeronave.

## Instalação

### Blender 4.1 (pacote legado)

Arquivo: `Zips/xplane-obj-importer-0.12.2-blender41-legacy.zip`

1. Abra `Edit > Preferences > Add-ons`.
2. Clique em `Install...` (ou `Install from Disk...`) e selecione o ZIP.
3. Ative a caixa **X-Plane OBJ Importer (OBJ8)**.

O ZIP contém uma única pasta `xplane_obj_importer/`; não é preciso descompactar manualmente.

## Uso

1. `File > Import > X-Plane OBJ (.obj)` para um OBJ só, ou `File > Import > X-Plane Aircraft (.acf)` para a aeronave inteira (todos os OBJs do `.acf`, cada um na sua coleção).
2. Escolha o `.obj` ou o `.acf` da X-Plane (por exemplo `Aircraft\Laminar Research\Cessna 172SP\objects\fuselage.obj`).
3. Ajuste as opções no diálogo de importação. As principais: **Automatic identification** (detecta sozinha o modo rig, a camada cockpit e a pose), **Import Animations as Rig** (cria os controles animados; frame 0 é a pose nativa do OBJ e os frames 1–100 percorrem cada dataref), **Export Compatibility with XPlane2Blender** (prepara a exportação; marque junto com o rig para preservar as animações), **Materials & Textures** (cria materiais e carrega as texturas) e **Include Hidden Geometry** (inclui triângulos em `ATTR_draw_disable`). No `.acf`, **Place objects by .acf offsets** aplica o offset de cada slot — só visual, não afeta a exportação.

O objeto é criado **na origem** `(0, 0, 0)`, sem recentralizar, com escala `1:1` em metros. O resumo da importação (triângulos, LODs, geometria oculta, texturas ausentes, comandos desconhecidos) aparece no console e no relatório do Blender.

## O que é importado

- **Malha:** triângulos de `VT`/`IDX`/`IDX10`/`TRIS`, com UVs e normais por canto (loop). Coordenadas X-Plane `(x, y, z)` → Blender `(x, -z, y)`, em metros.
- **LOD:** até 4 LODs por arquivo, com suas faixas (`ATTR_LOD`).
- **Animações:** blocos `ANIM_trans`/`ANIM_rotate` com keyframes viram controles animados (rig beta) ou pose estática, conforme a opção; `ANIM_hide`/`ANIM_show` e `ANIM_keyframe_loop` são preservados.
- **Manipuladores:** `ATTR_manip_*` (todos os 23 tipos) nas malhas; arquivos com manipuladores exportam como camada `cockpit`.
- **Luzes:** `LIGHT_PARAM`/`LIGHT_NAMED`/`LIGHT_CUSTOM`/`LIGHT_SPILL_CUSTOM` viram objetos LIGHT do Blender; `ATTR_light_level` é preservado por lote.
- **Partículas:** `EMITTER` + `PARTICLE_SYSTEM` viram emissores nativos (o `.pss` + `.png` precisam ficar ao lado do `.obj` re-exportado — há um operador de embalagem em `File > Import`).
- **Texturas e materiais:** `TEXTURE`, `TEXTURE_LIT`, `TEXTURE_NORMAL`/`TEXTURE_MAP`, com os atributos de material (`ATTR_hard`, `ATTR_poly_os`, `ATTR_shadow`, `ATTR_draped`, `ATTR_shade_flat/smooth`, `COCKPIT_REGION` e outros).
- **X-Plane 12:** `ATTR_hud_glass`, chuva/calor/limpador, `GLOBAL_luminance`, `TEXTURE_MAP` com 3 slots, `LOAD_CENTER`, `ATTR_landing_gear` e `DECAL_LIB` (referenciado; o conteúdo do `.dcl` não é lido).
- **Aeronave inteira:** o modo `.acf` importa todos os OBJs do `.acf`, cada um na sua coleção, com wreckage/prefill separados e luzes `_lite` como referência.

## Limitações conhecidas

- O conteúdo dos arquivos `.pss` (partículas) e `.dcl` (decals) nunca é lido — eles são referenciados e embalados byte a byte, e precisam ficar ao lado do `.obj` re-exportado.
- O alpha de `LIGHT_SPILL_CUSTOM` não roundtripa (o Blender só tem RGB); ele é dobrado na cor, o que é visualmente exato para luzes aditivas.
- O rig anima só transformações de corpo rígido por dataref (rotação e translação); não há animação esquelética nem lógica de simulador.
- O modo `.acf` importa os OBJs da aeronave; as partes paramétricas do `.acf` (asas, trem, motores, hélices, portas, `PANEL_3D`/`PANEL_2D`) não são importadas.

**Responsabilidade do usuário:** você é responsável pela aeronave que editar — inclusive aeronaves pagas (payware). O importador não verifica licenças nem impede a edição de nenhum arquivo; respeite os termos da aeronave que você estiver editando.

## Estrutura do projeto

```
xplane_obj_importer/       add-on
  __init__.py              bl_info e registro
  parser.py                parser OBJ8 em Python puro (sem bpy)
  blender_import.py        operador, malha, materiais, texturas e rig de animação
  xplane_patch_xp2b.py     patch em memória do XPlane2Blender (linhas e posição da raiz)
  blender_manifest.toml    manifesto da extensão para Blender 4.2+
tests/                     testes (parser 211, integração no Blender 82, roundtrip 114)
tools/
  build_zips.py            gera e verifica os ZIPs em Zips/
  verify_delivery.py       abre os ZIPs finais, instala e testa em perfis limpos
Zips/                      pacotes prontos para instalação
```

## Compilar e testar

```powershell
python tools/build_zips.py --legacy-only
python -m unittest discover -s tests -p test_parser.py
blender -b --factory-startup --python-exit-code 1 -P tests/test_blender_import.py
blender -b --factory-startup --python-exit-code 1 -P tests/test_roundtrip.py -- "D:/Documentos/XPlane2Blender-master" "caminho/gear.obj"
```
