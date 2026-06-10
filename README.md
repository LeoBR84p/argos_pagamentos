# Pagamentos

Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\activate

Executar dashboard (Argos):

uv run dashboard.py

python -m pytest --cov=src

1. Ajustar src/config.py
    > START_TRAIN + END_TRAIN
    > START_FIT + END_FIT
    > ajustar CONTAMINATION em todos os modelos (exceto redes neurais): sugestão inicial 0.0025

2. Executar ingestion.py

    > Extrai e transforma informações do SAP para parquet
    > Janela SAP deve estar aberta

        - python src/ingestion.py

    > O Script sinaliza se alguma linha não foi ingerida corretamente (desconsiderar linha [9] - usualmente o header).
    > Se for o caso, abrir o arquivo xlsx com mesmo nome e sufixo "skipped" e tratar as linhas
    > Executar o script abaixo para incorporar ao arquivo total

        - python src/ingestion.py --fix

3. executar atualização da base de usuários

    > Adicionar em input/users arquivo da ARH de empregados ativos ao final do mês
    > Rodar o script para criar a base de associação de userid com lotação area_depto

        - python src/base_users.py

    > Pode ser selecionado um range de arquivos para processamento. Ao final, rodar o comando de condensação squash. Ele remove dados duplicados e mantém apenas os registros que indicam alteração de cargo e lotação

        - python src/base_users.py --squash

4. executar atualização da base de parceiros de negócio (bp)

    > Importante para conhecer os destinatários de recursos

        - python src/base_bp.py

    > Após o comando, abrir o sap e executar a atualização da base. A aplicação irá consultar na transação BP os parceiros de negócio e preencher informações de nome e cpf_cnpj

    > ATENÇÃO: GUIA SAP DEVE ESTAR EM PARCEIRO GERAL

        - python src/base_bp.py --updatesap

    > É normal que alguns destinos permaneçam vazios sem atualização (atualmente 81). São registros que não possuem detalhes de nome e cpf_cnpj no cadastro SAP.

5. executar features.py

        - python src/features.py 

6. analisar tamanho dos embeddings categóricos -

        - python src/analyze_embedding.py

    > observar recomendação no output IK_EMBEDDING_DIM
    > alterar arquivo em src/analyze/embedding_decisions_template_DATA_HORA.json

        - analyst: seu LOGIN
        - decision_data: data
        - justification: nova execução do modelo (ou outro texto desejado)
        - approved: alterar para true
        "ik_embedding_dim": X, (já vem preenchido com a sugestão)

    > rodar comando para gravar decisão

        - python src/set_embedding.py (escolher os arquivos com a data correta)

7. treinar os embeddings

    > rodar comando

        - python src/train_embedding_ik.py

    > Atenção para degeneração nos embeddings - cumvar para destino e areas devem ser representativos (acima de 0,55 pelo menos) - quanto maior cumvar (cumulative explained variance) mais cada embedding explica da variância dos dados associados (melhor os bairros densos de vizinhança)

8. rodar modelo de sanidade - benford

        - python src/models/_benford.py

9. rodar modelos de distribuição e distância, dependentes de contamination (ordem sugerida: iqr, mcd, copod, gmm, ecod, isoforest, hbos, benfordregression, kdeadaptive, knn, eif, lof, fastabod )

        - python src/models/_iqr.py
        - python src/models/_mcd.py
        - python src/models/_copod.py
        - python src/models/_gmm.py
        - python src/models/_ecod.py
        - python src/models/_isoforest.py
        - python src/models/_hbos.py
        - python src/models/_benfordregression.py
        - python src/models/_kdeadaptive.py
        - python src/models/_knn.py
        - python src/models/_eif.py
        - python src/models/_lof.py
        - python src/models/_fastabod.py

10. Analisar contamination

        - python src/analyze_contamination.py

    > Verificar src/analyze/contamination_elbow_report_DATA_HORA.html
    Sugestão de usar valor central dos valores de contamination, excluindo modelos que não convergiram (pode ocorrer com KDE e KNN pode ficar near cap)
    > Preencher src/analyze/contamination_decisions_template_DATA_HORA.json
        - analyst: seu LOGIN
        - decision_date: data
        - justification: medianda dos valores de contamination
        - approved: alterar para true
        "contamination_new": valor em float sem aspas

        - python src/set_contamination.py
        > escolher os arquivos corretos e confirmar

11. Rodar novamente os modelos que usam contamination (exceto iqr, benford e redes neurais)

        - python src/models/_mcd.py
        - python src/models/_copod.py
        - python src/models/_gmm.py
        - python src/models/_ecod.py
        - python src/models/_isoforest.py
        - python src/models/_hbos.py
        - python src/models/_benfordregression.py
        - python src/models/_kdeadaptive.py
        - python src/models/_knn.py
        - python src/models/_eif.py
        - python src/models/_lof.py
        - python src/models/_fastabod.py

12. Rodar as redes neurais

        - python src/models/_autoencoder.py
        - python src/models/_tcnautoencoder.py

13. Analisar probabilidades conjuntas de erro e acerto de cada modelo Wi, Peso em K e ScoreR

    > Wi é a chance estimada do modelo acertar (encontrar uma atipicidade)
    > Peso em k é a chance do modelo falhar (modelo não encontrar uma atipicidade), não confundir com Falso Positivo
    > O valor k indica, em uma votação cega (sem saber qual modelo está votando, mas assumindo um mínimo de 5 e na certeza de que 1 modelo subótimo vota) qual seria o número de modelos necessários para garantir 99% e 99,99% de certeza de que dados documentos contábeis são uma anomalia
    > O valor k é calibrado como uma taxa estimada de erro/novelty, que é um fator phi revisado humanamente (Human in the loop). O projeto foi iniciado com uma taxa de erro = 0,25 e novelty =0,75 (ou seja, após aplicação piloto, 75% dos valores atípicos foram assumidos como alterações legítimas de comportamento que não indicam erro). Ao longo do tempo, com a aplicação do método, uma matriz de confusão deve ser produzida, permitindo a atualização do fator phi e ajuste.
    > O resultado dessa análise indica um corte mínimo K 99% ou K 99.99%
    > Valor K deve ser alterado em config.py

        - python src/probability.py
        - python src/probability.py --only-prints

14. Gerar conjunto de registros para analise com IA (opcional)

    > ScoreR é a chance de um determinado registro ser o não um erro, dados os modelos que o apontaram.

        - python src/outcome_reader.py --only-prints
        - python src/outcome_reader.py

    > Atualizar corte de modelos votantes em config.py (MIN_MODELS_FOR_ANALYZE_IA)

15. Analise com IA

    > Inserir login e senha da rede para conexão AWS, além de escolher o arquivo correto de input

        - python src/proxy.py --run "python src/analyze_ia.py"

16. Extra

    > Executar testes
        - python -m pytest --cov=src --cov-branch
