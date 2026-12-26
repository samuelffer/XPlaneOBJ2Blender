# TODO — X-Plane OBJ Importer (pendências)

## Identificação automática na importação — FEITO na 0.8.0 (2026-12-24)

A ideia do Samuel (2026-12-24) está implementada: a caixinha
"Automatic identification" (ligada por padrão) detecta sozinha o modo rig,
a camada cockpit e a pose a partir do conteúdo do arquivo; desligada, valem
as caixinhas manuais de hoje. Também feito na 0.8.0: importação de `.acf`
inteiro (uma coleção por OBJ, wreckage/prefill excluídos) e a hierarquia de
coleções `<arquivo>` / `<arquivo>.obj`. Detalhes em
`test/reports/VERIFY-0.8.0.md`.

## Correções do .acf — FEITO na 0.8.1 (2026-12-24)

- Slot 0 do Cessna G1000 (cockpit todo em `ATTR_draw_disable`): tentativa
  com geometria oculta no modo `.acf`; resolução de caminho com fallbacks
  (nome puro, sem diferenciar maiúsculas/minúsculas).
- `particles.obj`: emissores como marcadores Empty; relatório com o motivo
  real de cada falha/pulo.
- Luzes `_lite` do `.acf` como luzes de referência na coleção "ACF Lights"
  (não exportam).
- Posicionamento pelo `.acf` ligado por padrão + operador de limpeza
  (`File > Import > Clear X-Plane .acf Placement`); correção do aviso do
  "double-offset trap" (verificado que não acontece no XPlane2Blender 4.5.0).
- Performance: numpy no parser e na soldagem de vértices; progresso
  fracionário por arquivo. B738: 16,90 s → 13,55 s.
- Validação em 6 aeronaves Laminar (C172 G1000, C172, B738, B58, C90B,
  MD-80). Detalhes em `test/reports/VERIFY-0.8.1.md`.

## Empties flutuantes, raiz e luzes — FEITO na 0.9.0 (2026-12-24)

- Rebase de controles de translação sobre o centro da malha controlada
  (limiar 0,25 m ou 50% da diagonal); pivôs de rotação nunca movidos;
  auditoria WRONG-BASE = 0 no SF-50 gear, C172 gear+cockpit_panel e
  B738.acf; canais preservados (B738: 1110/1110).
- Raiz Empty de cada arquivo **fica no datum do OBJ (0,0,0)** — a âncora
  do arquivo. A tentativa de movê-la para o centroide das malhas
  (média dos vértices) foi **revertida antes da entrega**: a exportação
  continuava correta, mas na cena cada arquivo deslocava pelo seu
  próprio centroide (SF-50 gear: 2,8 m; B738 maingear: −19,47 m) e a
  aeronave se desmontava na viewport; compensar os filhos deslocaria a
  exportação, porque o exportador escreve tudo relativo à raiz. As
  exportações são byte a byte idênticas às da 0.8.1 novamente, e um
  novo teste de montagem da cena (`tests/test_scene_assembly.py`) trava
  as posições das malhas contra a 0.8.1 (≤1 mm).
- Colapso estreito de wrappers estáticos (na prática 0 nas aeronaves
  Laminar; os 118 `keyed_trans` sem malha do B738 são canais e ficam).
- Operador standalone "Clear X-Plane .acf Placement" removido do menu;
  posicionamento continua como caixinha no diálogo (ligado por padrão);
  `_clear_acf_placement()` continua como função interna.
- Luzes/emissores sob portador com keyframes: matriz de repouso real do
  portador (corrige ~6 m nas luzes de cauda do Cessna); roundtrip verifica
  luzes em pose (leme −20/0/20, ≤1 mm) e compara posição efetiva;
  `lights.txt` carregado antes de exportar no teste; avisos para
  `LIGHT_NAMED` com `LIGHT_PARAM_DEF` (cancela a exportação no xp2b) e
  `LIGHT_SPILL_CUSTOM` com alpha != 1.
- Aviso de poucos triângulos visíveis + muitos ocultos (C172 cockpit:
  4 visíveis + 6.556 ocultos) no modo de um OBJ e no modo `.acf`.
- Validação em 6 aeronaves Laminar com os mesmos números da 0.8.1.
  Detalhes em `test/reports/VERIFY-0.9.0.md`.

## Detents, manipuladores ocultos, MAGNET, partículas — FEITO na 0.10.0 (2026-12-25)

- Chaves duplicadas (detents) não colapsam mais: cada chave ganha seu
  próprio quadro na prévia. B747 `Cockpit_OH1.obj`: 4,31 mm → 1,49 µm;
  `Cockpit_Pedestal1.obj`: 19,29 mm → 1,12 µm; sintético
  `test/synthetic/detent.obj` no roundtrip.
- Manipuladores em triângulos `ATTR_draw_disable` (click-spots) agora são
  importados como malhas no-draw com o manipulador aplicado: censo com
  XPlane2Blender nas 7 aeronaves, **2.327/2.327 aplicados** (na 0.9.0
  eram ~11). Relatório do `.acf` contabiliza manipuladores por arquivo;
  `C90B_cockpit.obj` entrou no roundtrip (276 parsed).
- `MAGNET` preservado (14 linhas, Empties nativos em camada cockpit,
  verbatim na raiz fora dela); `ATTR_solid_camera` por material
  (alinhado com os baldes nos arquivos reais); avisos do parser no modo
  `.acf` (18 no conjunto).
- Partículas de verdade: `EMITTER` com direção e índice vira Empty
  `emitter_particle` nativo + `particle_system_file` na camada. B738
  13/13, C90B 18/18 no roundtrip; controle negativo sem `PARTICLE_SYSTEM`
  volta aos marcadores + aviso. O conteúdo do `.pss` continua sem ser
  importado (só as linhas `EMITTER`/`PARTICLE_SYSTEM`).
- Validação em 7 aeronaves Laminar (B747-400 entra): G1000 26/26, C172
  39/39, B738 33/33, B58 13/13, C90B 32/32, MD-80 33/33, B747 32/32,
  nenhuma falha, 2.571.043 triângulos. Matriz de compatibilidade medida:
  `test/reports/COMPATIBILITY-0.10.0.md` (66,7% / 91,3% / 93,3% /
  geral 83,8%). Benchmark contra o cpuwolf feito (`BENCHMARK.md`):
  precisão medida 0,020 mm vs 0,48 m publicado (C90B cockpit),
  0,051 mm vs 23,8 m publicado (MD-82 gear_main).
- Testes: parser 147, integração no Blender 53, roundtrip 23 arquivos
  manual+auto + controle negativo de partículas. Detalhes em
  `test/reports/VERIFY-0.10.0.md`.

## Atributos de material, luzes, retry de geometria oculta, embalagem de partículas — FEITO na 0.11.0 (2026-12-25)

- Todos os atributos de material do OBJ8 agora fazem roundtrip: `ATTR_hard`/
`ATTR_hard_deck`, `ATTR_poly_os` (com reset `ATTR_poly_os 0` via atributo
personalizado, que o XPlane2Blender não escreve sozinho), `ATTR_shadow`/
`ATTR_no_shadow` (inclusive `GLOBAL_no_shadow`), `ATTR_draped` (muda a
camada para `scenery`), `ATTR_shade_flat`/`ATTR_shade_smooth` (como
`use_smooth` por face), `ATTR_layer_group`, `COCKPIT_REGION`, `TILTED`.
Lotes mistos viram malhas separadas no modo rig e no modo estático
(o modo estático da 0.10.0 fundia tudo numa malha só e perdia o estado
de todos os lotes menos o dominante). 11 novos sintéticos em
`test/synthetic/` no roundtrip (manual + auto).
- `ATTR_light_level_reset` verificado (63 linhas): o XPlane2Blender escreve
o reset só na transição com→sem nível; com o lote sem nível primeiro,
0 linhas — correto, não é perda.
- `ATTR_cockpit_region` corrigido (off-by-one da 0.10.0): `str(region+1)`;
a região entra na chave dos baldes (rig e estático).
- Luzes sem rotação estática do autocorrect: nomeadas miram no DXYZ do
`lights.txt`; sob portador com chaves, mira no quadro 1; sob rotação
estática, a orientação é absorvida pela luz. C172SP `lights.obj`: 1
`ANIM_begin` legítimo, 0 rotações estáticas; MD-80 `lights.obj`: 0.
- Alpha de `LIGHT_CUSTOM` (token 3 é alpha, não energia) e de
`LIGHT_SPILL_CUSTOM` dobrado na cor RGB; B747 `Cockpit_Lights.obj`:
24 spills RGB (0,0,0), alpha 1.
- Cockpit do C172 comum (4 visíveis + 6.556 ocultos) agora re-importa com
geometria oculta sozinho (6.560 triângulos); o G1000 continua usando o
caminho de 0 visíveis. A12 dispara sobre o total de ocultos, não sobre
o `skipped` (a contagem 6.556 do DESIGN-0.11 era o total, não o skipped).
- Embalagem de partículas (B5): novo operador
`import_scene.xplane_package_particles` copia `.pss` + `.png` (linhas
`TEXTURE`) para junto do `.obj` re-exportado, byte a byte — T20 verificado
com B738 e C90B reais. O importador grava o `.pss` original na raiz.
- Performance: C90B `cockpit2` 1,42 s → 1,14 s (−20%); B738 `.acf` 35,31 s
→ 33,96 s (−4%); B747 `.acf` +2% (ruído). `_NUMPY_MIN_TRIS` 512 → 0,
rebase refeito (mapa de filhos 1× por arquivo + bboxes em cache),
`calc_edges=True` removido de `make_mesh_object` (experimento: idêntico
byte a byte no mesh de 429k triângulos).
- Validação em 7 aeronaves Laminar: G1000 26/26, C172 39/39, B738 33/33,
B58 13/13, C90B 32/32, MD-80 33/33, B747 32/32, nenhuma falha, 2.571.063
triângulos (+20 no C172 comum, o retry). Matriz de compatibilidade medida:
`test/reports/COMPATIBILITY-0.11.0.md` (86,7% / 91,3% / 96,7% / geral
91,5%). Testes: parser 179, integração no Blender 68, roundtrip 40
arquivos manual+auto + controle negativo de partículas. Detalhes em
`test/reports/VERIFY-0.11.0.md`.

## LODs secundários, linhas, trem de pouso, DECAL_LIB, X-Plane 12 — FEITO na 0.12.0 (2026-12-25)

- LODs secundários (B1): até 4 LODs importam com faixas `near`/`far` na
camada e vetor de LOD por malha/luz/Empty (`override_lods`, nunca
todo-falso). Luzes idênticas em LODs diferentes são deduplicadas com o
vetor unido. 5º LOD em diante avisa e é descartado (limite de 4 baldes
do XPlane2Blender). Sintéticos `lod_selective`, `lod_additive`,
`lod_five` no roundtrip (manual + auto).
- Linhas (B2): `VLINE`/`LINES` viram malhas só de arestas (cor por
vértice, peso 9000+) e re-exportam via patch em memória do
XPlane2Blender dentro do add-on (`xplane_patch_xp2b.py`, só 4.5.0,
idempotente, fallback seguro). A instalação do XPlane2Blender do
usuário nunca é tocada. Teste de degradação com o patch desligado
(`lines_patch_off`).
- Trem de pouso (B3): `ATTR_landing_gear` vira Empty `wheel` nativo
(tipo, índices, ângulos) e o texto faz roundtrip. Partial: o significado
dos índices `gear_index`/`wheel_index` no simulador segue sem
confirmação — falta um arquivo real do XP12.20 ou a documentação da
Laminar (6 incógnitas em `DESIGN-0.12.md` §3.3).
- `DECAL_LIB` (B4): referência via `file_decal1`/`file_decal2` (só
`.dcl`) + operador `import_scene.xplane_package_decals` que copia os
`.dcl` byte a byte. O conteúdo do `.dcl` nunca é lido.
`DECAL_PARAMS*` inline é lido e avisado, não re-exportado.
- Grupo C (XP12): `ATTR_hud_glass` por malha; `RAIN_scale`/
`RAIN_friction`, `THERMAL_texture`/`THERMAL_source`/`THERMAL_source2`,
`WIPER_texture`/`WIPER_param`; `GLOBAL_luminance` (+ apelido
`GLOBAL_luminence`); `GLOBAL_tint`; `SLOPE_LIMIT`/`REQUIRE_WET`/
`REQUIRE_DRY`; `smoke_*` lido, avisado e descartado (inoperante desde
o 12.1.0); `LOAD_CENTER` (nova linha na matriz, via patch); e
`ATTR_cockpit_device` com parâmetros de verdade (bus, canal,
auto-adjust, luminância) — na 0.11.0 só eram contados. Emissores em
arquivo `ATTR_draped` re-exportam com a camada `scenery`.
- `TEXTURE_MAP` com 3 slots separados (normal / material_gloss /
gloss); `TEXTURE_MAP` + `TEXTURE_NORMAL` juntos avisam e preferem o
`TEXTURE_MAP`. Ressalva: o XPlane2Blender recusa `material_gloss` +
`gloss` juntos — nesse caso o importador mantém `material_gloss` e
descarta `gloss` com aviso (ver `VERIFY-0.12.0.md` §Desvios).
- Validação em 7 aeronaves Laminar, números idênticos aos da 0.11.0:
G1000 26/26, C172 39/39, B738 33/33, B58 13/13, C90B 32/32, MD-80
33/33, B747 32/32, nenhuma falha, 2.571.063 triângulos, 6.274 malhas
(±0 em tudo). Matriz de compatibilidade medida:
`test/reports/COMPATIBILITY-0.12.0.md` (98,9% / 91,3% / 96,7% / geral
95,6%). Testes: parser 211, integração no Blender 82, roundtrip 57
arquivos manual+auto + controle negativo de partículas. Detalhes em
`test/reports/VERIFY-0.12.0.md`.

## Outras pendências

- Suporte a Blender 4.2+ (formato de extensão) — planejado para a 1.0.0.
- Partículas: o efeito `.pss` em si não é importado (só as linhas
  `EMITTER`/`PARTICLE_SYSTEM`); desde a 0.11.0 o operador de embalagem
  copia `.pss` + `.png` para junto do `.obj` re-exportado.
- Direção dos SPOT `_lite` usa uma convenção de offset de slot (assunção,
  não verificada contra o simulador).
- Re-exportações da 0.12.0 ainda não foram voadas no X-Plane (a 0.6.0 e
  a 0.7.0 foram, no C172); nenhuma aeronave de terceiros validada.
  Falta o teste de voo do Samuel (checklist em `VERIFY-0.12.0.md` §A14).
- Validar edição de malha animada e adição de objetos novos no cockpit com
  re-exportação (ex.: adicionar um objeto no painel e ver no simulador).
- Sem arquivo real do XP12: o significado de `gear_index`/`wheel_index`
  (`ATTR_landing_gear`) e o comportamento no simulador dos itens do
  Grupo C (`ATTR_hud_glass`, `RAIN_*`/`THERMAL_*`/`WIPER_*`,
  `GLOBAL_luminance`, `TEXTURE_MAP`, `ATTR_cockpit_device`,
  `LOAD_CENTER`) seguem "implementado, aguardando arquivo de teste".
  O Samuel pode procurar um arquivo com `ATTR_landing_gear` na
  instalação do XP12 ou na demo (F-14, C172SP, B738, A330).
- 1.0.0 (planejado): porte para Blender 4.2–4.5, validação em aeronaves
  de terceiros, `_vrconfig.txt`, e o sign-off de voo do Samuel.
