// File I/O gate: the nxdk C runtime and Win32 file API on D: (DVD, read-only) and E: (hard disk).
// Expects fs/fileio from tests/gates: cdrom0/data/hello.txt, cdrom0/data/b.dat, cdrom0/data/sub/.
#include <stdio.h>
#include <string.h>
#include <windows.h>
#include <nxdk/mount.h>
#include <xboxkrnl/xboxkrnl.h>

static int pass, fail;
#define CHECK(name, cond)                                                                    \
    do {                                                                                     \
        if (cond) pass++;                                                                    \
        else {                                                                               \
            fail++;                                                                          \
            DbgPrint("fileio: FAIL %s (line %d, error %lu)\n", name, __LINE__, GetLastError()); \
        }                                                                                    \
    } while (0)

int main(void)
{
    static const char hello[] = "the quick brown fox jumps\n";
    char buf[256];
    DWORD n = 0;

    CHECK("mount E", nxMountDrive('E', "\\Device\\Harddisk0\\Partition1\\"));
    CHECK("mount C", nxMountDrive('C', "\\Device\\Harddisk0\\Partition2\\"));
    CHECK("mount E twice fails", !nxMountDrive('E', "\\Device\\Harddisk0\\Partition1\\"));
    DWORD drives = GetLogicalDrives();
    DbgPrint("fileio: drives %08lx\n", drives);
    CHECK("drive bitmask C D E", drives == ((1u << 2) | (1u << 3) | (1u << 4)));

    // C runtime on the DVD
    FILE *f = fopen("D:\\data\\hello.txt", "rb");
    CHECK("fopen D", f != NULL);
    if (f) {
        memset(buf, 0, sizeof buf);
        size_t got = fread(buf, 1, sizeof buf - 1, f);
        CHECK("fread", got == 26 && !strcmp(buf, hello));
        CHECK("feof", feof(f));
        fseek(f, 10, SEEK_SET);
        CHECK("fseek+fgetc", fgetc(f) == 'b');
        fclose(f);
    }

    // Win32 on the DVD: case-insensitive names, pointer moves, errors
    HANDLE h = CreateFileA("D:\\DATA\\Hello.TXT", GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    CHECK("open mixed case", h != INVALID_HANDLE_VALUE);
    CHECK("GetFileSize", GetFileSize(h, NULL) == 26);
    SetFilePointer(h, 4, NULL, FILE_BEGIN);
    memset(buf, 0, sizeof buf);
    CHECK("ReadFile at 4", ReadFile(h, buf, 5, &n, NULL) && n == 5 && !memcmp(buf, "quick", 5));
    CHECK("SetFilePointer end-4", SetFilePointer(h, -4, NULL, FILE_END) == 22);
    CHECK("ReadFile tail", ReadFile(h, buf, 100, &n, NULL) && n == 4 && !memcmp(buf, "mps\n", 4));
    CHECK("ReadFile at EOF", ReadFile(h, buf, 100, &n, NULL) && n == 0);
    CloseHandle(h);
    h = CreateFileA("D:\\nope.txt", GENERIC_READ, 0, NULL, OPEN_EXISTING, 0, NULL);
    CHECK("missing file", h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_NOT_FOUND);
    h = CreateFileA("D:\\nodir\\x.txt", GENERIC_READ, 0, NULL, OPEN_EXISTING, 0, NULL);
    CHECK("missing dir", h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PATH_NOT_FOUND);
    h = CreateFileA("D:\\new.txt", GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    CHECK("DVD is read-only", h == INVALID_HANDLE_VALUE);

    // directory listing (sorted, case-insensitive)
    WIN32_FIND_DATAA fd;
    char names[256] = "";
    h = FindFirstFileA("D:\\data\\*", &fd);
    CHECK("FindFirstFile", h != INVALID_HANDLE_VALUE);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            strcat(names, fd.cFileName);
            strcat(names, (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? "/ " : " ");
        } while (FindNextFileA(h, &fd));
        CHECK("FindNextFile end", GetLastError() == ERROR_NO_MORE_FILES);
        FindClose(h);
    }
    DbgPrint("fileio: D:\\data = %s\n", names);
    CHECK("listing", !strcmp(names, "b.dat hello.txt sub/ "));
    h = FindFirstFileA("D:\\data\\*.txt", &fd);
    CHECK("wildcard", h != INVALID_HANDLE_VALUE && !strcmp(fd.cFileName, "hello.txt") && !FindNextFileA(h, &fd));
    if (h != INVALID_HANDLE_VALUE) FindClose(h);

    // writes on E:
    CHECK("CreateDirectory", CreateDirectoryA("E:\\save", NULL));
    CHECK("CreateDirectory exists", !CreateDirectoryA("E:\\save", NULL) && GetLastError() == ERROR_ALREADY_EXISTS);
    f = fopen("E:\\save\\a.bin", "wb");
    CHECK("fopen wb", f != NULL);
    if (f) {
        for (int i = 0; i < 1000; i++) fputc((i * 7) & 0xFF, f);
        fclose(f);
    }
    f = fopen("E:\\save\\a.bin", "rb");
    if (f) {
        int ok = 1;
        for (int i = 0; i < 1000; i++) ok &= fgetc(f) == ((i * 7) & 0xFF);
        CHECK("read back", ok && fgetc(f) == EOF);
        fseek(f, 0, SEEK_END);
        CHECK("ftell", ftell(f) == 1000);
        fclose(f);
    } else CHECK("fopen rb", 0);
    f = fopen("E:\\save\\a.bin", "ab");
    if (f) { fwrite("0123456789", 1, 10, f); fclose(f); }
    WIN32_FILE_ATTRIBUTE_DATA ad;
    CHECK("append size", GetFileAttributesExA("E:\\save\\a.bin", GetFileExInfoStandard, &ad) && ad.nFileSizeLow == 1010);
    h = CreateFileA("E:\\save\\a.bin", GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
    SetFilePointer(h, 100, NULL, FILE_BEGIN);
    CHECK("SetEndOfFile", SetEndOfFile(h) && GetFileSize(h, NULL) == 100);
    CHECK("WriteFile", WriteFile(h, "xyz", 3, &n, NULL) && n == 3 && GetFileSize(h, NULL) == 103);
    CloseHandle(h);
    h = CreateFileA("E:\\save\\a.bin", GENERIC_WRITE, 0, NULL, CREATE_NEW, 0, NULL);
    CHECK("CREATE_NEW on existing", h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_EXISTS);
    CHECK("MoveFile", MoveFileA("E:\\save\\a.bin", "E:\\save\\b.bin"));
    CHECK("old name gone", GetFileAttributesA("E:\\save\\a.bin") == INVALID_FILE_ATTRIBUTES);
    CHECK("new name", GetFileAttributesA("E:\\save\\b.bin") != INVALID_FILE_ATTRIBUTES);
    CHECK("dir attribute", GetFileAttributesA("E:\\save") & FILE_ATTRIBUTE_DIRECTORY);
    CHECK("RemoveDirectory non-empty", !RemoveDirectoryA("E:\\save"));
    CHECK("DeleteFile", DeleteFileA("E:\\save\\b.bin"));
    CHECK("RemoveDirectory", RemoveDirectoryA("E:\\save"));
    CHECK("gone", GetFileAttributesA("E:\\save") == INVALID_FILE_ATTRIBUTES);
    ULARGE_INTEGER avail, total, freeb;
    CHECK("GetDiskFreeSpaceEx", GetDiskFreeSpaceExA("E:\\", &avail, &total, &freeb) && total.QuadPart > avail.QuadPart && avail.QuadPart > 0);

    // a handle held across a wait (the fileio_state gate saves and reloads during the Sleep); opening and closing
    // more files afterwards (enough to reach the held file's id if ids were reused) must leave it readable
    HANDLE held = CreateFileA("D:\\DATA\\Hello.TXT", GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    CHECK("held open", held != INVALID_HANDLE_VALUE);
    Sleep(500);
    static HANDLE more[64];
    int opened = 0;
    for (int i = 0; i < 64; i++) {
        more[i] = CreateFileA("D:\\data\\b.dat", GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
        opened += more[i] != INVALID_HANDLE_VALUE;
    }
    CHECK("open after the wait", opened == 64);
    memset(buf, 0, sizeof buf);
    CHECK("held read with others open", ReadFile(held, buf, 26, &n, NULL) && n == 26 && !strcmp(buf, hello));
    for (int i = 0; i < 64; i++) CloseHandle(more[i]);
    SetFilePointer(held, 0, NULL, FILE_BEGIN);
    memset(buf, 0, sizeof buf);
    CHECK("held read", ReadFile(held, buf, 26, &n, NULL) && n == 26 && !strcmp(buf, hello));
    CloseHandle(held);

    DbgPrint("fileio: FILEIO %s %d/%d\n", fail ? "FAIL" : "PASS", pass, pass + fail);
    HalReturnToFirmware(HalQuickRebootRoutine);
    return 0;
}
