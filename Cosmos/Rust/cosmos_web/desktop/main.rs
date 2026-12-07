//! Linux desktop host for the existing TypeScript and Rust/Wasm workshop.
use std::env;
use std::ffi::{c_char, c_int, c_ulong, c_void, CString};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::ptr;
use std::thread;
use std::time::Duration;

type Widget = *mut c_void;

#[link(name = "libgtk-3.so.0", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
  fn gtk_init_check(argc: *mut c_int, argv: *mut *mut *mut c_char) -> c_int;
  fn gtk_window_new(window_type: c_int) -> Widget;
  fn gtk_window_set_title(window: Widget, title: *const c_char);
  fn gtk_window_set_default_size(window: Widget, width: c_int, height: c_int);
  fn gtk_container_add(container: Widget, widget: Widget);
  fn gtk_widget_show_all(widget: Widget);
  fn gtk_main();
  fn gtk_main_quit();
}

#[link(name = "libgobject-2.0.so.0", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
  fn g_signal_connect_data(
    instance: Widget,
    signal: *const c_char,
    handler: unsafe extern "C" fn(Widget, Widget),
    data: Widget,
    destroy_data: Option<unsafe extern "C" fn(Widget, Widget)>,
    flags: c_int,
  ) -> c_ulong;
  fn g_object_unref(object: Widget);
}

#[link(
  name = "libwebkit2gtk-4.1.so.0",
  kind = "dylib",
  modifiers = "+verbatim"
)]
extern "C" {
  fn webkit_web_context_new_ephemeral() -> Widget;
  fn webkit_web_view_new_with_context(context: Widget) -> Widget;
  fn webkit_web_view_load_uri(view: Widget, uri: *const c_char);
}

unsafe extern "C" fn close_window(_window: Widget, _data: Widget) {
  // GTK invokes this on its main thread before destroying the top-level window.
  unsafe { gtk_main_quit() };
}

fn content_type(path: &str) -> Option<&'static str> {
  Some(match path.rsplit_once('.')?.1 {
    "html" => "text/html; charset=utf-8",
    "css" => "text/css; charset=utf-8",
    "js" => "text/javascript; charset=utf-8",
    "wasm" => "application/wasm",
    _ => return None,
  })
}

fn route(target: &str) -> Option<&str> {
  let path = target.split('?').next()?;
  match path {
    "/" | "/cold-gas.html" => Some("cold-gas.html"),
    _ => {
      let name = path.strip_prefix("/assets/")?;
      if name.is_empty()
        || !name.bytes().all(|byte| {
          byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
        })
        || name.contains("..")
        || content_type(name).is_none()
      {
        return None;
      }
      Some(&path[1..])
    }
  }
}

fn respond(mut socket: TcpStream, dist: &Path) -> std::io::Result<()> {
  socket.set_read_timeout(Some(Duration::from_secs(2)))?;
  socket.set_write_timeout(Some(Duration::from_secs(2)))?;
  let request = {
    let mut reader = BufReader::new(&socket).take(8192);
    let mut first_line = String::new();
    reader.read_line(&mut first_line)?;
    let mut header = String::new();
    loop {
      header.clear();
      if reader.read_line(&mut header)? == 0
        || header == "\r\n"
        || header == "\n"
      {
        break;
      }
    }
    first_line
  };
  let mut first_line = request.split_ascii_whitespace();
  let method = first_line.next().unwrap_or_default();
  let target = first_line.next().unwrap_or_default();

  if let Some(relative) =
    route(target).filter(|_| matches!(method, "GET" | "HEAD"))
  {
    let path = dist.join(relative);
    // The files are build outputs. A canonical-path check keeps even
    // a symlinked build artifact inside the folder that the user opened.
    if let Ok(resolved) = path.canonicalize() {
      if resolved.starts_with(dist) {
        if let Ok(body) = fs::read(resolved) {
          write!(
                        socket, "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\n\
                        Connection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n",
                        content_type(relative).unwrap(), body.len(),
                    )?;
          if method == "GET" {
            socket.write_all(&body)?;
          }
          return Ok(());
        }
      }
    }
  }
  socket.write_all(
    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
  )
}

fn open(dist: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
  let dist = dist.canonicalize()?;
  if !dist.join("cold-gas.html").is_file() {
    return Err(
      "build the Cold-Gas Workshop before starting the desktop host".into(),
    );
  }
  let server = TcpListener::bind(("127.0.0.1", 0))?;
  let url = CString::new(format!(
    "http://{}/cold-gas.html?desktop=1",
    server.local_addr()?
  ))?;

  // GTK and WebKit objects are created and used on the GTK main thread.
  // The container owns the view, and the view retains the ephemeral context.
  unsafe {
    if gtk_init_check(ptr::null_mut(), ptr::null_mut()) == 0 {
      return Err("GTK could not open the Linux desktop display".into());
    }
    let context = webkit_web_context_new_ephemeral();
    let view = webkit_web_view_new_with_context(context);
    g_object_unref(context);
    let window = gtk_window_new(0);
    gtk_window_set_title(window, c"Cold-Gas Workshop".as_ptr());
    gtk_window_set_default_size(window, 1280, 925);
    g_signal_connect_data(
      window,
      c"destroy".as_ptr(),
      close_window,
      ptr::null_mut(),
      None,
      0,
    );
    gtk_container_add(window, view);
    thread::spawn(move || {
      for socket in server.incoming().flatten() {
        let _ = respond(socket, &dist);
      }
    });
    webkit_web_view_load_uri(view, url.as_ptr());
    gtk_widget_show_all(window);
    println!("Cold-Gas Workshop desktop: {}", url.to_string_lossy());
    gtk_main();
  }
  Ok(())
}

fn main() {
  let result = env::args_os()
    .nth(1)
    .map(PathBuf::from)
    .ok_or_else(|| "usage: cold-gas-desktop PATH_TO_BUILT_WEB".into())
    .and_then(open);
  if let Err(error) = result {
    eprintln!("Cold-Gas Workshop: {error}");
    std::process::exit(1);
  }
}
