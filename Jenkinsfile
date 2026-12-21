pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        timeout(time: 30, unit: 'MINUTES')
    }

    stages {
        stage('Setup') {
            steps {
                sh 'make setup'
            }
        }

        stage('Tests') {
            steps {
                sh 'make test'
            }
        }

        stage('Prepare data') {
            steps {
                sh 'make prepare_data'
            }
        }

        stage('Train and track with MLflow') {
            steps {
                sh '''
                    set -eu

                    venv/bin/mlflow server \
                        --host 127.0.0.1 \
                        --port 5000 \
                        --backend-store-uri "sqlite:///$WORKSPACE/mlflow.db" \
                        --default-artifact-root "$WORKSPACE/mlartifacts" \
                        > mlflow-server.log 2>&1 &
                    MLFLOW_PID=$!

                    cleanup_mlflow() {
                        kill "$MLFLOW_PID" 2>/dev/null || true
                        wait "$MLFLOW_PID" 2>/dev/null || true
                    }
                    trap cleanup_mlflow EXIT

                    ready=0
                    attempt=0
                    while [ "$attempt" -lt 30 ]; do
                        if ! kill -0 "$MLFLOW_PID" 2>/dev/null; then
                            cat mlflow-server.log
                            exit 1
                        fi
                        if curl --fail --silent http://127.0.0.1:5000/health >/dev/null; then
                            ready=1
                            break
                        fi
                        attempt=$((attempt + 1))
                        sleep 2
                    done
                    if [ "$ready" -ne 1 ]; then
                        cat mlflow-server.log
                        echo "MLflow did not become ready in time." >&2
                        exit 1
                    fi

                    make train

                    if venv/bin/python -c "from mlflow.tracking import MlflowClient; import sys; sys.exit(0 if any(v.current_stage == 'Staging' for v in MlflowClient().search_model_versions(\"name='RandomForestClassifier'\")) else 1)"; then
                        make predict
                    else
                        echo "No MLflow model version is in Staging; skipping staging prediction."
                    fi
                '''
            }
        }

        stage('API smoke test') {
            steps {
                sh '''
                    set -eu

                    make deploy > api-server.log 2>&1 &
                    API_PID=$!

                    cleanup_api() {
                        kill "$API_PID" 2>/dev/null || true
                        wait "$API_PID" 2>/dev/null || true
                    }
                    trap cleanup_api EXIT

                    ready=0
                    attempt=0
                    while [ "$attempt" -lt 30 ]; do
                        if ! kill -0 "$API_PID" 2>/dev/null; then
                            cat api-server.log
                            exit 1
                        fi
                        if curl --fail --silent http://127.0.0.1:8000/ >/dev/null; then
                            ready=1
                            break
                        fi
                        attempt=$((attempt + 1))
                        sleep 2
                    done
                    if [ "$ready" -ne 1 ]; then
                        cat api-server.log
                        echo "FastAPI did not become ready in time." >&2
                        exit 1
                    fi

                '''
            }
        }
    }
}
