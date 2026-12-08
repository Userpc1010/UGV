#include "dufomapnode.h"
#include <QDebug>
#include <cstring>
#include <Eigen/Geometry>

DufomapNode::DufomapNode(QObject* parent) : QObject(parent) {
    // Создаём карту: resolution, levels
    map_ = std::make_unique<MapType>(resolution_, 16);

    // Параметры интеграции (соответствуют dufomap.toml)
    params_.inflate_unknown = d_p_;
    params_.inflate_unknown_compensation = true;
    params_.inflate_hits_dist = d_s_;
    params_.parallel = true;
    params_.num_threads = 0; // авто
    params_.ray_passthrough_hits = false;
    params_.min_range = 0.3f; // для Mid-360
    params_.max_range = 40.0f;
    params_.hit_depth = 0;
    params_.miss_depth = 0;
}

DufomapNode::~DufomapNode() {
    if (stead_guard_ && stead_data_) delete[] stead_data_;
    if (dyn_guard_ && dyn_data_) delete[] dyn_data_;
}

void DufomapNode::convertBodyToWorld(const float* body_pcl, uint32_t size_pcl,
                                     const float* T_arr_16,
                                     ufo::PointCloud& cloud,
                                     ufo::Pose6f& pose) {
    // 1. Извлекаем позу из T_arr_16 (row-major 4x4)
    Eigen::Matrix4f T;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            T(i, j) = T_arr_16[i * 4 + j];

    Eigen::Matrix3f R = T.block<3, 3>(0, 0);
    Eigen::Vector3f t = T.block<3, 1>(0, 3);

    // 2. Заполняем Pose6f (translation + quaternion)
    pose.translation = ufo::Vector3f(t.x(), t.y(), t.z());
    Eigen::Quaternionf q(R);
    q.normalize();
    pose.rotation = ufo::Quaternionf(q.w(), q.x(), q.y(), q.z());

    // 3. Конвертируем точки из body в world (DUFOMap работает в world)
    cloud.clear();
    cloud.reserve(size_pcl);
    for (uint32_t i = 0; i < size_pcl; ++i) {
        Eigen::Vector3f p_body(body_pcl[i * 3 + 0],
                               body_pcl[i * 3 + 1],
                               body_pcl[i * 3 + 2]);
        Eigen::Vector3f p_world = R * p_body + t;
        cloud.emplace_back(ufo::Point(p_world.x(), p_world.y(), p_world.z()));
    }
}

void DufomapNode::onPointCloud(const float* body_pcl, uint32_t size_pcl,
                               const float* T_arr_16, double scan_stamp) {
    if (!body_pcl || size_pcl == 0 || !T_arr_16) return;

    std::memcpy(T_arr_saved_, T_arr_16, 16 * sizeof(float));
    frame_counter_++;

    // 1. Конвертация в ufo::PointCloudColor + ufo::Pose6f
    ufo::PointCloud cloud;
    ufo::Pose6f pose;
    convertBodyToWorld(body_pcl, size_pcl, T_arr_16, cloud, pose);

    // 2. Интеграция в DUFOMap
    ufo::insertPointCloud(*map_, cloud, pose.translation, params_, false);

    // 3. Периодический propagate (для обновления внутренних узлов)
    if (frame_counter_ % propagate_every_n_ == 0) {
        map_->propagateModified();
    }

    // 4. Классификация точек
    //    Для каждой точки из исходного облака проверяем, попала ли она в void-регион
    if (stead_guard_ && stead_data_) { delete[] stead_data_; stead_data_ = nullptr; stead_guard_ = false; }
    if (dyn_guard_ && dyn_data_) { delete[] dyn_data_; dyn_data_ = nullptr; dyn_guard_ = false; }

    stead_data_ = new float[size_pcl * 3];
    dyn_data_   = new float[size_pcl * 3];
    stead_size_ = 0;
    dyn_size_   = 0;

    // Извлекаем R и t для обратной конвертации
    Eigen::Matrix4f T;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            T(i, j) = T_arr_saved_[i * 4 + j];
    Eigen::Matrix3f R = T.block<3, 3>(0, 0);
    Eigen::Vector3f t = T.block<3, 1>(0, 3);

    for (uint32_t i = 0; i < size_pcl; ++i) {
        Eigen::Vector3f p_body(body_pcl[i * 3 + 0],
                               body_pcl[i * 3 + 1],
                               body_pcl[i * 3 + 2]);
        Eigen::Vector3f p_world = R * p_body + t;

        // Проверка: попала ли точка в void-регион
        bool is_dynamic = map_->seenFree(ufo::Point(p_world.x(), p_world.y(), p_world.z()));

        if (is_dynamic) {
            // dynamic -> world
            uint32_t k = dyn_size_++;
            dyn_data_[k * 3 + 0] = p_world.x();
            dyn_data_[k * 3 + 1] = p_world.y();
            dyn_data_[k * 3 + 2] = p_world.z();
        } else {
            // static -> R * p_body (как в MDetectorNode)
            Eigen::Vector3f p_static = R * p_body;
            uint32_t k = stead_size_++;
            stead_data_[k * 3 + 0] = p_static.x();
            stead_data_[k * 3 + 1] = p_static.y();
            stead_data_[k * 3 + 2] = p_static.z();
        }
    }

    stead_guard_ = stead_size_ > 0;
    dyn_guard_   = dyn_size_ > 0;

    // 5. Эмиссия сигналов
    emit staticPointsReady(stead_data_, stead_size_, T_arr_saved_);
    if (state_windosw == 2) {
        emit dynamicPointsReady(dyn_data_, dyn_size_, T_arr_saved_);
    }
}

void DufomapNode::WindowState(uint8_t state) {
    state_windosw = state;
    qDebug() << "[DufomapNode] window state ->" << int(state);
}
