pipeline {
    agent any
    stages {
        stage('Fetch Data') {
            steps {
                echo 'Скачиваем датасет Zara...'
                sh '''
                    . /var/lib/jenkins/workspace/my_env/bin/activate
                    cd /var/lib/jenkins/workspace/download
                    python3 data_fetch.py
                '''
            }
        }
        stage('Train Model') {
            steps {
                echo 'Обучаем RandomForestRegressor...'
                sh '''
                    . /var/lib/jenkins/workspace/my_env/bin/activate
                    cd /var/lib/jenkins/workspace/download
                    python3 train_model.py
                '''
            }
        }
        stage('Deploy') {
            steps {
                echo 'Запускаем Flask REST API...'
                sh '''
                    . /var/lib/jenkins/workspace/my_env/bin/activate
                    cd /var/lib/jenkins/workspace/download
                    export BUILD_ID=dontKillMe
                    export JENKINS_NODE_COOKIE=dontKillMe
                    nohup python3 app.py > app.log 2>&1 &
                    sleep 5
                '''
            }
        }
        stage('Test') {
            steps {
                echo 'Проверяем сервис...'
                sh '''
                    curl http://127.0.0.1:5003/invocations \
                      -H "Content-Type: application/json" \
                      --data '{"inputs":[["en-US", "ZARA", "InStock", "NewCondition", "Color Pale pink | 0219/805", "S/M/L"]]}'
                '''
            }
        }
    }
}
