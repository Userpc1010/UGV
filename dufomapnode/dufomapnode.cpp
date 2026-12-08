#include <QThread>
#include "dufomapnode.h"
#include <map/ufomap.hpp>
#include <map/types.hpp>
#include <map/point_cloud.hpp>
#include <math/pose6.hpp>
#include <geometry/point.hpp>
#include <map/integration/integration_parameters.hpp>
#include <cstring>
#include <QDebug>
#include <QElapsedTimer>
#include <Eigen/Geometry>
#include <cmath>
#include <omp.h>

class DufomapImpl {
public:
    using MapType = ufo::Map<ufo::MapType::SEEN_FREE | ufo::MapType::REFLECTION | ufo::MapType::LABEL>;
    std::unique_ptr<MapType> map;
    ufo::IntegrationParams params;

    float* stead_data = nullptr;
    bool stead_guard = false;
    uint32_t stead_size = 0;

    float* dyn_data = nullptr;
    bool dyn_guard = false;
    uint32_t dyn_size = 0;

    float T_arr_saved[16] = {0};
    int frame_counter = 0;

    double total_integration_ms = 0.0;
    double total_classification_ms = 0.0;
    int total_frames = 0;

    DufomapImpl() {
        // [map]
        map = std::make_unique<MapType>(0.1, 20);  // resolution = 0.1, levels = 20

        // [important]
        params.inflate_unknown = 1;                 // d_p
        params.inflate_hits_dist = 0.2f;            // d_s

        // [integration]
        params.inflate_unknown_compensation = true;
        params.ray_passthrough_hits = true;
        params.down_sampling_method = ufo::DownSamplingMethod::NONE;
        params.min_range = 0.2f;
        params.max_range = -1.0f;                   // без ограничения
        params.only_valid = false;
        params.hit_depth = 0;
        params.miss_depth = 0;
        params.ray_casting_depth = 0;               // (есть в toml, но не в params?)
        params.ray_casting_method = ufo::RayCastingMethod::PROPER;  // simple_ray_casting = false
        params.simple_ray_casting_factor = 1.0f;
        params.parallel = true;
        params.num_threads = 10;                     // авто (8 * hardware_concurrency)

    }

    ~DufomapImpl() {
        if (stead_guard && stead_data) delete[] stead_data;
        if (dyn_guard && dyn_data) delete[] dyn_data;
    }
};

DufomapNode::DufomapNode(QObject* parent) : QObject(parent), impl_(std::make_unique<DufomapImpl>()) {
    qDebug() << "[DufomapNode] initialized: resolution=0.1, d_p=1, d_s=0.2, max_range=40";
}
DufomapNode::~DufomapNode() = default;

void DufomapNode::onPointCloud(const float* body_pcl, uint32_t size_pcl,
                               const float* T_arr_16, double scan_stamp) {
    if (!body_pcl || size_pcl == 0 || !T_arr_16) return;
    std::memcpy(impl_->T_arr_saved, T_arr_16, 16 * sizeof(float));
    impl_->frame_counter++;
    impl_->total_frames++;

    // Извлекаем R и t
    Eigen::Matrix4f T;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            T(i, j) = T_arr_16[i * 4 + j];
    Eigen::Matrix3f R = T.block<3, 3>(0, 0);
    Eigen::Vector3f t = T.block<3, 1>(0, 3);

    // Проверка на NaN в позе
    if (std::isnan(t.x()) || std::isnan(t.y()) || std::isnan(t.z())) {
        qDebug() << "[DufomapNode] NaN in pose, skipping frame";
        return;
    }

    const bool log_verbose = (impl_->frame_counter % 10 == 0);
    if (log_verbose) {
        qDebug().nospace() << "[DufomapNode] frame=" << impl_->frame_counter
                           << " in: size=" << size_pcl
                           << " stamp=" << scan_stamp;
    }

    // Конвертация в ufo::PointCloud (без смещения)
    ufo::PointCloud cloud;
    cloud.reserve(size_pcl);
    for (uint32_t i = 0; i < size_pcl; ++i) {
        Eigen::Vector3f p_body(body_pcl[i * 3 + 0], body_pcl[i * 3 + 1], body_pcl[i * 3 + 2]);
        Eigen::Vector3f p_world = R * p_body + t;

        // Проверка на NaN
        if (std::isnan(p_world.x()) || std::isnan(p_world.y()) || std::isnan(p_world.z())) {
            continue;
        }
        cloud.emplace_back(ufo::Point(p_world.x(), p_world.y(), p_world.z()));
    }

    if (cloud.empty()) {
        qDebug() << "[DufomapNode] empty cloud after NaN filter, skipping";
        return;
    }

    // Поза
    ufo::Pose6f pose;
    pose.translation = ufo::Vector3f(t.x(), t.y(), t.z());
    Eigen::Quaternionf q(R);
    q.normalize();
    pose.rotation = ufo::Quaternionf(q.w(), q.x(), q.y(), q.z());

    if (std::isnan(R(0,0)) || std::isnan(R(1,1)) || std::isnan(R(2,2))) {
        qDebug() << "[DufomapNode] NaN in rotation, skipping frame";
        return;
    }

    qDebug() << "[DufomapNode] cloud size after filter:" << cloud.size();

    // Интеграция с таймером
    QElapsedTimer timer;
    timer.start();
    ufo::insertPointCloud(*impl_->map, cloud, pose.translation, impl_->params, true);

    int free_count = 0;
    for (auto& p : cloud) {
        if (impl_->map->seenFree(p)) free_count++;
    }
    qDebug() << "[DufomapNode] free voxels:" << free_count << "of" << cloud.size();

    // Проверяем, есть ли вообще SEEN_FREE воксели в карте
    qDebug() << "[DufomapNode] map size:" << impl_->map->size();  // если есть метод size()

    int seen_free_count = 0;
    for (auto node : impl_->map->query(ufo::pred::SeenFree())) {
        seen_free_count++;
    }
    qDebug() << "[DufomapNode] SEEN_FREE nodes in map:" << seen_free_count;

    double integration_ms = timer.nsecsElapsed() / 1e6;
    impl_->total_integration_ms += integration_ms;

    if (log_verbose) {
        qDebug().nospace() << "[DufomapNode] integration: " << integration_ms << " ms";
    }

    // Классификация с таймером
    timer.restart();
    if (impl_->stead_guard && impl_->stead_data) { delete[] impl_->stead_data; impl_->stead_data = nullptr; impl_->stead_guard = false; }
    if (impl_->dyn_guard && impl_->dyn_data) { delete[] impl_->dyn_data; impl_->dyn_data = nullptr; impl_->dyn_guard = false; }

    impl_->stead_data = new float[size_pcl * 3];
    impl_->dyn_data = new float[size_pcl * 3];
    impl_->stead_size = 0;
    impl_->dyn_size = 0;

    for (uint32_t i = 0; i < size_pcl; ++i) {
        Eigen::Vector3f p_body(body_pcl[i * 3 + 0], body_pcl[i * 3 + 1], body_pcl[i * 3 + 2]);
        Eigen::Vector3f p_world = R * p_body + t;

        if (std::isnan(p_world.x()) || std::isnan(p_world.y()) || std::isnan(p_world.z())) {
            continue;
        }

        bool is_dynamic = impl_->map->seenFree(
            ufo::Point(p_world.x(), p_world.y(), p_world.z())
        );
        if (is_dynamic) {
            uint32_t k = impl_->dyn_size++;
            impl_->dyn_data[k * 3 + 0] = p_world.x();
            impl_->dyn_data[k * 3 + 1] = p_world.y();
            impl_->dyn_data[k * 3 + 2] = p_world.z();
        } else {
            Eigen::Vector3f p_static = R * p_body;
            uint32_t k = impl_->stead_size++;
            impl_->stead_data[k * 3 + 0] = p_static.x();
            impl_->stead_data[k * 3 + 1] = p_static.y();
            impl_->stead_data[k * 3 + 2] = p_static.z();
        }
    }
    double classification_ms = timer.nsecsElapsed() / 1e6;
    impl_->total_classification_ms += classification_ms;

    impl_->stead_guard = impl_->stead_size > 0;
    impl_->dyn_guard = impl_->dyn_size > 0;

    if (log_verbose) {
        float dyn_frac = (impl_->stead_size + impl_->dyn_size > 0)
            ? 100.f * float(impl_->dyn_size) / float(impl_->stead_size + impl_->dyn_size)
            : 0.f;
        qDebug().nospace() << "[DufomapNode] out:"
                           << " static=" << impl_->stead_size
                           << " dynamic=" << impl_->dyn_size
                           << " dyn_frac=" << dyn_frac << "%"
                           << " classif=" << classification_ms << " ms"
                           << " window=" << int(state_windosw);
    }

    if (impl_->frame_counter % 50 == 0) {
        double avg_int = impl_->total_integration_ms / impl_->total_frames;
        double avg_cls = impl_->total_classification_ms / impl_->total_frames;
        qDebug().nospace() << "[DufomapNode] STATS:"
                           << " frames=" << impl_->total_frames
                           << " avg_integration=" << avg_int << " ms"
                           << " avg_classification=" << avg_cls << " ms"
                           << " total_time=" << (impl_->total_integration_ms + impl_->total_classification_ms) << " ms";
    }

    emit staticPointsReady(impl_->stead_data, impl_->stead_size, impl_->T_arr_saved);
    if (state_windosw == 2)  emit dynamicPointsReady(impl_->dyn_data, impl_->dyn_size, impl_->T_arr_saved);
}

void DufomapNode::WindowState(uint8_t state) {
    state_windosw = state;
    qDebug() << "[DufomapNode] window state ->" << int(state);
}
