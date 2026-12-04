#include <Python.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <crt_externs.h>
#include <pwd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define IDENTIFIER "ai.grogu.seaglass-reader"

static int initialize(const char *entry, const char *root)
{
    const char *paths[] = {"lib/python3.13", "lib/python3.13/lib-dynload", "deps"};
    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.parse_argv = 0;
    config.use_environment = 0;
    config.site_import = 0;
    config.user_site_directory = 0;
    config.safe_path = 1;
    config.write_bytecode = 0;
    config.install_signal_handlers = 0;
    config.pathconfig_warnings = 0;
    config.configure_c_stdio = 0;
    config.module_search_paths_set = 1;

    PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, entry);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesString(&config, &config.executable, entry);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesString(&config, &config.home, root);
    char *argv[] = {IDENTIFIER};
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesArgv(&config, 1, argv);
    for (size_t i = 0; i < sizeof(paths) / sizeof(*paths) && !PyStatus_Exception(status); i++) {
        char path[PATH_MAX];
        if (snprintf(path, sizeof(path), "%s/%s", root, paths[i]) >= (int)sizeof(path)) {
            status = PyStatus_Error("Payload path too long.");
            break;
        }
        wchar_t *wide = Py_DecodeLocale(path, NULL);
        if (!wide) {
            status = PyStatus_Error("Invalid payload path.");
            break;
        }
        status = PyWideStringList_Append(&config.module_search_paths, wide);
        PyMem_RawFree(wide);
    }
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    return !PyStatus_Exception(status);
}

static int dispatch(PyObject *module, PyObject *request, const char *root)
{
    char database[PATH_MAX];
#ifdef SEAGLASS_SYNTHETIC_PROOF
    // This separately built binary never resolves the owner's home directory.
    if (snprintf(database, sizeof(database), "%s/../synthetic.db", root) >= (int)sizeof(database))
        return 0;
#else
    (void)root;
    struct passwd *owner = getpwuid(501);
    if (!owner || !owner->pw_dir || owner->pw_dir[0] != '/' ||
        snprintf(database, sizeof(database), "%s/Library/Messages/chat.db", owner->pw_dir) >=
            (int)sizeof(database))
        return 0;
#endif

    PyObject *handler = PyObject_GetAttrString(module, "dispatch");
    PyObject *db_path = handler ? PyUnicode_DecodeFSDefault(database) : NULL;
    PyObject *result = db_path ? PyObject_CallFunctionObjArgs(handler, db_path, request, NULL) : NULL;
    int ok = result == Py_None;
    Py_XDECREF(result);
    Py_XDECREF(db_path);
    Py_XDECREF(handler);
    return ok;
}

int main(int argc, char **argv)
{
    (void)argv;
    if (argc != 1) {
        fputs("Seaglass reader accepts no arguments.\n", stderr);
        return 2;
    }
    static char *empty_environment[] = {NULL};
    *_NSGetEnviron() = empty_environment;

    char path[PATH_MAX], entry[PATH_MAX], root[PATH_MAX];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0 || !realpath(path, entry))
        goto failed;
    const char suffix[] = "/bin/" IDENTIFIER;
    size_t length = strlen(entry);
    if (length <= sizeof(suffix) - 1 || strcmp(entry + length - sizeof(suffix) + 1, suffix))
        goto failed;
    memcpy(root, entry, length - sizeof(suffix) + 1);
    root[length - sizeof(suffix) + 1] = '\0';

#ifndef SEAGLASS_SYNTHETIC_PROOF
    if (getuid() != 501 || geteuid() != 501)
        goto failed;
#endif

    if (!initialize(entry, root))
        goto failed;
    PyObject *module = PyImport_ImportModule("reader_host");
    PyObject *read_request = module ? PyObject_GetAttrString(module, "read_request") : NULL;
    PyObject *request = read_request ? PyObject_CallNoArgs(read_request) : NULL;
    int eof = request == Py_None;
    int ok = eof || (request && PyDict_CheckExact(request) && dispatch(module, request, root));
    Py_XDECREF(request);
    Py_XDECREF(read_request);
    Py_XDECREF(module);
    ok = ok && !PyErr_Occurred();
    PyErr_Clear();
    if (Py_FinalizeEx() == 0 && ok) {
        if (!eof || (fputs("SEAGLASS_NO_READ_V1\n", stdout) != EOF && fflush(stdout) == 0))
            return 0;
    }

failed:
    fputs("Seaglass reader could not complete the request.\n", stderr);
    return 1;
}
