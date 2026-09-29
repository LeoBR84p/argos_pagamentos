import argparse
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from helpers import get_general_logger, log_execution_event
from paths import BASE_USERS, INPUT_DIR, PROCESSED_DIR


def main() -> None:
	"""Cria/atualiza base_users.parquet a partir de um Excel escolhido por índice."""
	parser = argparse.ArgumentParser(description="Consolidação de base users em parquet")
	parser.add_argument(
		"--squash",
		action="store_true",
		help="Mantém apenas a linha mais recente por chave (userid, area_depto, segmento, funcao).",
	)
	args = parser.parse_args()

	logger = get_general_logger(__file__)
	total_steps = 6
	users_dir = INPUT_DIR / "users"
	parquet_path = BASE_USERS
	legacy_parquet_path = users_dir / "base_users.parquet"

	_ensure_runtime_dirs(users_dir, PROCESSED_DIR)

	step_start = datetime.now()
	migrated = _migrate_legacy_parquet_if_needed(legacy_parquet_path, parquet_path)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"1/{total_steps} - preparar diretorios e migrar legado",
		start_time=step_start,
		end_time=step_end,
		result=f"migrado={migrated}; origem={legacy_parquet_path}; destino={parquet_path}",
	)

	if args.squash:
		_run_squash_only_mode(logger, parquet_path)
		return

	step_start = datetime.now()
	excel_files = _list_candidate_files(users_dir)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"2/{total_steps} - listar arquivos input/users",
		start_time=step_start,
		end_time=step_end,
		result=f"arquivos_disponiveis={len(excel_files)}",
	)
	print(f"[2/{total_steps}] arquivos disponíveis: {len(excel_files)}")

	if not excel_files:
		print("Nenhum arquivo .xls/.xlsx encontrado em input/users.")
		return

	step_start = datetime.now()
	selected_files = _select_files_by_index(excel_files)
	selected_names = ", ".join(fp.name for fp in selected_files)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"3/{total_steps} - selecionar arquivo(s)",
		start_time=step_start,
		end_time=step_end,
		result=f"arquivos={len(selected_files)}; nomes={selected_names}",
	)
	print(f"[3/{total_steps}] selecionados: {selected_names}")

	step_start = datetime.now()
	incoming_frames = []
	for file_path in selected_files:
		valid_until = _extract_valid_until_from_filename(file_path.name)
		incoming_frames.append(_load_and_transform_excel(file_path, valid_until))
	incoming_df = pd.concat(incoming_frames, ignore_index=True)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"4/{total_steps} - ler e transformar excel(s)",
		start_time=step_start,
		end_time=step_end,
		result=f"arquivos_processados={len(selected_files)}; linhas_transformadas={len(incoming_df)}",
	)
	print(f"[4/{total_steps}] linhas transformadas: {len(incoming_df):,}")

	step_start = datetime.now()
	combined_df, inserted_count, squashed_count = _merge_deduplicate_and_sort(
		parquet_path,
		incoming_df,
		squash=args.squash,
	)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"5/{total_steps} - consolidar append e deduplicar",
		start_time=step_start,
		end_time=step_end,
		result=(
			f"linhas_inseridas={inserted_count}; "
			f"linhas_removidas_squash={squashed_count}; "
			f"total_final={len(combined_df)}"
		),
	)
	print(
		f"[5/{total_steps}] inseridas: {inserted_count:,}; "
		f"removidas_squash: {squashed_count:,}; "
		f"total final: {len(combined_df):,}"
	)

	step_start = datetime.now()
	_write_parquet_snappy(parquet_path, combined_df)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"6/{total_steps} - gravar parquet",
		start_time=step_start,
		end_time=step_end,
		result=f"parquet={parquet_path}; linhas={len(combined_df)}",
	)
	print(f"[6/{total_steps}] parquet salvo: {parquet_path}")


def _run_squash_only_mode(logger, parquet_path: Path) -> None:
	"""Executa limpeza da base existente sem append: duplicados integrais + squash histórico."""
	total_steps = 3

	step_start = datetime.now()
	if not parquet_path.exists():
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"1/{total_steps} - validar base existente",
			start_time=step_start,
			end_time=step_end,
			result="base_inexistente",
		)
		print("[1/3] base_users.parquet não existe. Nada a processar no modo --squash.")
		return

	base_df = pq.read_table(parquet_path).to_pandas()
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"1/{total_steps} - carregar base existente",
		start_time=step_start,
		end_time=step_end,
		result=f"linhas_iniciais={len(base_df)}",
	)
	print(f"[1/3] base carregada: {len(base_df):,} linhas")

	step_start = datetime.now()
	clean_df, removed_full_dupes, removed_squash = _squash_existing_base(base_df)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"2/{total_steps} - eliminar duplicidades e squash",
		start_time=step_start,
		end_time=step_end,
		result=(
			f"duplicados_integrais_removidos={removed_full_dupes}; "
			f"duplicados_historicos_removidos={removed_squash}; "
			f"linhas_finais={len(clean_df)}"
		),
	)
	print(
		f"[2/3] removidos integrais: {removed_full_dupes:,}; "
		f"removidos históricos: {removed_squash:,}; "
		f"total final: {len(clean_df):,}"
	)

	step_start = datetime.now()
	_write_parquet_snappy(parquet_path, clean_df)
	step_end = datetime.now()
	log_execution_event(
		logger,
		executed_file=__file__,
		process_step=f"3/{total_steps} - gravar base limpa",
		start_time=step_start,
		end_time=step_end,
		result=f"parquet={parquet_path}; linhas={len(clean_df)}",
	)
	print(f"[3/3] parquet atualizado: {parquet_path}")


def _ensure_runtime_dirs(users_dir: Path, processed_dir: Path) -> None:
	"""Garante a existência das pastas input/users (entrada) e input/processed (saida)."""
	users_dir.mkdir(parents=True, exist_ok=True)
	processed_dir.mkdir(parents=True, exist_ok=True)


def _migrate_legacy_parquet_if_needed(legacy_path: Path, current_path: Path) -> bool:
	"""Move base_users legado de input/users para input/processed quando necessario."""
	if current_path.exists() or not legacy_path.exists():
		return False

	if legacy_path.is_dir():
		if any(legacy_path.iterdir()):
			raise IsADirectoryError(
				f"Caminho legado inválido: {legacy_path} é diretório não vazio. "
				"Remova ou mova os arquivos para concluir a migração."
			)
		legacy_path.rmdir()
		return False

	current_path.parent.mkdir(parents=True, exist_ok=True)
	legacy_path.replace(current_path)
	return True


def _list_candidate_files(users_dir: Path) -> list[Path]:
	"""Lista arquivos xls/xlsx ordenados por criação e nome em ordem decrescente."""
	candidates = [
		p
		for p in users_dir.iterdir()
		if p.is_file() and p.suffix.lower() in {".xls", ".xlsx"}
	]
	return sorted(candidates, key=lambda p: (p.stat().st_ctime, p.name.lower()), reverse=True)


def _select_files_by_index(files: list[Path]) -> list[Path]:
	"""Exibe lista numerada e retorna arquivo único ou intervalo informado pelo usuário."""
	print("\nSelecione um arquivo de input/users:")
	for idx, path in enumerate(files, start=1):
		ctime = datetime.fromtimestamp(path.stat().st_ctime).strftime("%Y-%m-%d %H:%M:%S")
		print(f"{idx}. {path.name} (criado em {ctime})")

	while True:
		choice = input(f"Indice [1-{len(files)}] ou intervalo [ex.: 1 - 20]: ").strip()
		parsed = _parse_index_or_range(choice, len(files))
		if parsed is None:
			print("Entrada inválida. Use um índice (ex.: 3) ou intervalo (ex.: 1 - 20).")
			continue
		start_idx, end_idx = parsed
		return files[start_idx - 1:end_idx]


def _parse_index_or_range(raw: str, max_idx: int) -> tuple[int, int] | None:
	"""Converte entrada de índice único ou intervalo para tupla (inicio, fim)."""
	text = raw.strip()
	if re.fullmatch(r"\d+", text):
		idx = int(text)
		if 1 <= idx <= max_idx:
			return idx, idx
		return None

	match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", text)
	if not match:
		return None

	start_idx = int(match.group(1))
	end_idx = int(match.group(2))
	if start_idx > end_idx:
		return None
	if start_idx < 1 or end_idx > max_idx:
		return None
	return start_idx, end_idx


def _extract_valid_until_from_filename(file_name: str) -> datetime:
	"""Extrai data dd.mm.aaaa do nome do arquivo e retorna datetime normalizado."""
	match = re.search(r"(\d{2}\.\d{2}\.\d{4})", file_name)
	if not match:
		raise ValueError(
			"Nome do arquivo não contém data no formato dd.mm.aaaa para preencher valid_until."
		)
	return datetime.strptime(match.group(1), "%d.%m.%Y")


def _load_and_transform_excel(file_path: Path, valid_until: datetime) -> pd.DataFrame:
	"""Lê Excel, mapeia colunas necessárias e aplica transformações de domínio."""
	df_raw = pd.read_excel(file_path, dtype=str)
	required_cols = ["User ID", "Lotação Completa", "Segmento", "Função Operacional"]
	missing = [col for col in required_cols if col not in df_raw.columns]
	if missing:
		raise ValueError(f"Arquivo {file_path.name} sem colunas obrigatórias: {missing}")

	out = pd.DataFrame(
		{
			"userid": df_raw["User ID"].astype("string").str.strip(),
			"area_depto": df_raw["Lotação Completa"].astype("string").str.strip().map(_truncate_area_depto),
			"segmento": df_raw["Segmento"].astype("string").str.strip(),
			"funcao": df_raw["Função Operacional"].astype("string").str.strip(),
		}
	)

	out["valid_until"] = pd.to_datetime(valid_until)

	# Remove linhas completamente vazias nas colunas de negócio.
	out = out.dropna(subset=["userid", "area_depto", "segmento", "funcao"], how="all")

	for col in ["userid", "area_depto", "segmento", "funcao"]:
		out[col] = out[col].astype("category")

	return out


def _truncate_area_depto(value: object) -> str | None:
	"""Trunca área antes da segunda '/' quando houver duas barras no texto."""
	if value is None:
		return None
	text = str(value).strip()
	if text == "" or text.lower() == "<na>":
		return None
	if text.count("/") >= 2:
		first, second, _rest = text.split("/", 2)
		return f"{first}/{second}"
	return text


def _merge_deduplicate_and_sort(parquet_path: Path, incoming_df: pd.DataFrame, squash: bool = False) -> tuple[pd.DataFrame, int, int]:
	"""Faz append lógico, deduplica e opcionalmente mantém apenas o registro mais recente por chave."""
	_prepare_parquet_output_path(parquet_path)

	if parquet_path.exists():
		existing_df = pq.read_table(parquet_path).to_pandas()
	else:
		existing_df = pd.DataFrame(columns=["userid", "area_depto", "segmento", "funcao", "valid_until"])

	combined = _normalize_dedup_keys(pd.concat([existing_df, incoming_df], ignore_index=True))
	combined = combined.drop_duplicates(subset=["userid", "area_depto", "segmento", "funcao", "valid_until"])
	inserted_count = len(combined) - len(existing_df)
	squashed_count = 0

	if squash:
		before_squash = len(combined)
		combined = _apply_squash_latest_valid_until(combined)
		squashed_count = before_squash - len(combined)

	combined["valid_until"] = pd.to_datetime(combined["valid_until"], errors="coerce")
	combined = combined.sort_values(
		by=["valid_until", "area_depto", "segmento", "funcao", "userid"],
		ascending=[True, True, True, True, True],
		kind="mergesort",
	).reset_index(drop=True)

	for col in ["userid", "area_depto", "segmento", "funcao"]:
		combined[col] = combined[col].astype("string").astype("category")

	return combined, max(inserted_count, 0), max(squashed_count, 0)


def _squash_existing_base(base_df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
	"""Aplica limpeza em base existente sem append, removendo duplicados integrais e históricos."""
	work = _normalize_dedup_keys(base_df.copy())

	before_full = len(work)
	work = work.drop_duplicates(subset=["userid", "area_depto", "segmento", "funcao", "valid_until"])
	removed_full_dupes = before_full - len(work)

	before_squash = len(work)
	work = _apply_squash_latest_valid_until(work)
	removed_squash = before_squash - len(work)

	work["valid_until"] = pd.to_datetime(work["valid_until"], errors="coerce")
	work = work.sort_values(
		by=["valid_until", "area_depto", "segmento", "funcao", "userid"],
		ascending=[True, True, True, True, True],
		kind="mergesort",
	).reset_index(drop=True)

	for col in ["userid", "area_depto", "segmento", "funcao"]:
		work[col] = work[col].astype("string").astype("category")

	return work, max(removed_full_dupes, 0), max(removed_squash, 0)


def _normalize_dedup_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Uniformiza os tipos das chaves de deduplicação antes de `drop_duplicates`.

	A base relida do parquet traz `valid_until` como `datetime.date` (date64) e as colunas
	textuais como `category`, enquanto a planilha recém-transformada traz `valid_until` como
	`Timestamp`. Sem uniformizar, valores iguais não são reconhecidos como duplicados e a
	reimportação da mesma planilha duplica linhas. Converte `valid_until` para
	`datetime64[ns]` normalizado à meia-noite e `userid`, `area_depto`, `segmento` e `funcao`
	para `string`.

	Args:
		df: DataFrame com colunas `userid`, `area_depto`, `segmento`, `funcao` e `valid_until`.

	Returns:
		O próprio `df` com as cinco colunas de chave convertidas.

	Raises:
		KeyError: Se qualquer coluna de chave estiver ausente em `df`.
	"""
	for col in ["userid", "area_depto", "segmento", "funcao"]:
		df[col] = df[col].astype("string")
	df["valid_until"] = pd.to_datetime(df["valid_until"], errors="coerce").dt.normalize()
	return df


def _apply_squash_latest_valid_until(df: pd.DataFrame) -> pd.DataFrame:
	"""Mantém somente o registro de valid_until mais recente por chave de usuário/configuração."""
	work = df.copy()
	work["valid_until"] = pd.to_datetime(work["valid_until"], errors="coerce")
	work = work.sort_values(
		by=["userid", "area_depto", "segmento", "funcao", "valid_until"],
		ascending=[True, True, True, True, True],
		kind="mergesort",
	)
	work = work.drop_duplicates(subset=["userid", "area_depto", "segmento", "funcao"], keep="last")
	return work


def _parquet_schema() -> pa.Schema:
	"""Retorna schema Arrow de saída da base_users com UTF-8 e date64."""
	return pa.schema(
		[
			pa.field("userid", pa.dictionary(pa.int32(), pa.string())),
			pa.field("area_depto", pa.dictionary(pa.int32(), pa.string())),
			pa.field("segmento", pa.dictionary(pa.int32(), pa.string())),
			pa.field("funcao", pa.dictionary(pa.int32(), pa.string())),
			pa.field("valid_until", pa.date64()),
		]
	)


def _write_parquet_snappy(parquet_path: Path, df: pd.DataFrame) -> None:
	"""Persiste DataFrame em parquet com compressão snappy e schema explícito."""
	_prepare_parquet_output_path(parquet_path)
	table = pa.Table.from_pandas(df, schema=_parquet_schema(), preserve_index=False)
	pq.write_table(table, parquet_path, compression="snappy")


def _prepare_parquet_output_path(parquet_path: Path) -> None:
	"""Garante que o destino parquet seja arquivo e remove diretório vazio indevido."""
	parquet_path.parent.mkdir(parents=True, exist_ok=True)

	if not parquet_path.exists():
		return

	if parquet_path.is_dir():
		if any(parquet_path.iterdir()):
			raise IsADirectoryError(
				f"Destino inválido: {parquet_path} é diretório não vazio e não pode ser sobrescrito como arquivo parquet."
			)
		parquet_path.rmdir()


if __name__ == "__main__":
	main()
