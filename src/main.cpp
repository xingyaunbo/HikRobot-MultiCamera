#include <QApplication>

#include "mainwindow.h"

/**
 * 程序入口。
 * 只负责创建 Qt 应用与主窗口：相机枚举/打开全部由 MultiCameraWindow 内部完成，
 * 因此这里不需要任何海康 SDK 初始化（MV_CC_EnumDevices 会自行加载传输层）。
 */
int main(int argc, char* argv[])
{
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("MultiCameraPro"));

    MultiCameraWindow window;
    window.show();

    return app.exec();
}
